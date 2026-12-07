"""Build isolated condition indexes and run paired Gemini RAG inference."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from google import genai

from utils.experiment_config import (
    load_local_environment,
    parse_example_ids,
    resolve_google_api_key,
    select_examples,
    write_run_manifest,
)
from utils.rag_pipeline import (
    embed_text_batch,
    generate_answer,
    load_index,
    make_condition_documents,
    pair_directory,
    retrieve,
    evidence_slot_trace,
)


def read_pairs(path):
    with Path(path).open(encoding="utf-8") as source:
        pairs = json.load(source)
    if not isinstance(pairs, list):
        raise TypeError("Frozen pair dataset must be a JSON array")
    for pair in pairs:
        if not pair.get("pair_id") or not pair.get("question"):
            raise ValueError("Each frozen pair must contain pair_id and question")
        if set(pair.get("conditions", {})) != {"original", "edited"}:
            raise ValueError(f"Pair {pair.get('pair_id')} must contain original and edited conditions")
    return pairs


def select_pairs(pairs, args):
    records = [dict(pair, id=pair["pair_id"]) for pair in pairs]
    return select_examples(
        records,
        sample_limit=args.sample_limit,
        example_ids=parse_example_ids(args.example_ids),
        seed=args.seed,
    )


def source_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_file(index_root, pair_id, condition):
    return pair_directory(index_root, pair_id) / f"{condition}.json"


def build_indexes(args, parser, client, pairs):
    if args.chunk_size < 1 or args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        parser.error("Require --chunk_size > 0 and 0 <= --chunk_overlap < --chunk_size.")
    if args.embedding_batch_size < 1:
        parser.error("--embedding_batch_size must be positive.")
    if args.embedding_dimensions < 1:
        parser.error("--embedding_dimensions must be positive.")
    if args.max_retries < 0 or args.retry_backoff_seconds < 0:
        parser.error("--max_retries and --retry_backoff_seconds must be non-negative.")
    if args.embedding_dimensions < 1:
        parser.error("--embedding_dimensions must be positive.")

    index_root = Path(args.index_path or Path(args.output_path) / "indexes")
    index_root.mkdir(parents=True, exist_ok=True)
    frozen_hash = source_sha256(args.frozen_pairs)
    staged = []
    pair_documents = {}
    for pair in pairs:
        for condition in ("original", "edited"):
            path = index_file(index_root, pair["pair_id"], condition)
            if path.exists() and not args.rebuild_index:
                with path.open(encoding="utf-8") as existing_file:
                    previous = json.load(existing_file)
                if (previous.get("source_sha256") == frozen_hash
                        and previous.get("embedding_model_name") == args.embedding_model_name
                        and previous.get("embedding_dimensions") == args.embedding_dimensions
                        and previous.get("chunk_size") == args.chunk_size
                        and previous.get("chunk_overlap") == args.chunk_overlap):
                    continue
            documents = make_condition_documents(pair, condition, args.chunk_size, args.chunk_overlap)
            if not documents:
                raise ValueError(f"Pair {pair['pair_id']} has no indexable {condition} context")
            key = (pair["pair_id"], condition)
            pair_documents[key] = documents
            staged.extend((key, document) for document in documents)

    for start in range(0, len(staged), args.embedding_batch_size):
        batch = staged[start:start + args.embedding_batch_size]
        vectors = embed_text_batch(
            client,
            args.embedding_model_name,
            [document["text"] for _, document in batch],
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=args.embedding_dimensions,
            max_retries=args.max_retries,
            retry_backoff_seconds=args.retry_backoff_seconds,
        )
        for (_, document), vector in zip(batch, vectors):
            document["embedding"] = vector
        if args.request_interval_seconds > 0:
            time.sleep(args.request_interval_seconds)

    for (pair_id, condition), documents in pair_documents.items():
        destination = index_file(index_root, pair_id, condition)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as output:
            json.dump({
                "schema_version": "finrag-index-v1",
                "pair_id": pair_id,
                "condition": condition,
                "source_sha256": frozen_hash,
                "embedding_model_name": args.embedding_model_name,
                "embedding_dimensions": args.embedding_dimensions,
                "chunk_size": args.chunk_size,
                "chunk_overlap": args.chunk_overlap,
                "documents": documents,
            }, output, ensure_ascii=False)

    manifest = {
        "schema_version": "finrag-index-v1",
        "source_frozen_pairs": str(Path(args.frozen_pairs)),
        "source_sha256": frozen_hash,
        "embedding_model_name": args.embedding_model_name,
        "embedding_dimensions": args.embedding_dimensions,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "index_path": str(index_root),
        "indexed_pair_ids": [pair["pair_id"] for pair in pairs],
        "condition_indexes": 2 * len(pairs),
    }
    with (index_root / "index_manifest.json").open("w", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2, ensure_ascii=False)
    print(f"Indexes ready for {len(pairs)} pairs, with separate original and edited collections.")


def run_paired_inference(args, parser, client, pairs):
    if args.top_k < 1 or not 0 <= args.lexical_weight <= 1:
        parser.error("--top_k must be positive and --lexical_weight must be between 0 and 1.")
    if args.max_retries < 0 or args.retry_backoff_seconds < 0:
        parser.error("--max_retries and --retry_backoff_seconds must be non-negative.")
    index_root = Path(args.index_path or Path(args.output_path) / "indexes")
    run_path = Path(args.output_path) / "rag_outputs.jsonl"
    error_path = Path(args.output_path) / "rag_errors.jsonl"
    Path(args.output_path).mkdir(parents=True, exist_ok=True)
    source_hash = source_sha256(args.frozen_pairs)
    completed = 0
    error_count = 0
    query_embeddings = {}
    error_path.write_text("", encoding="utf-8")
    with run_path.open("w", encoding="utf-8") as output:
        for pair in pairs:
            for condition in ("original", "edited"):
                index_path = index_file(index_root, pair["pair_id"], condition)
                try:
                    documents = load_index(
                        index_path,
                        pair["pair_id"],
                        condition,
                        args.embedding_model_name,
                        args.embedding_dimensions,
                        args.chunk_size,
                        args.chunk_overlap,
                        source_hash,
                    )
                    if pair["pair_id"] not in query_embeddings:
                        query_embeddings[pair["pair_id"]] = embed_text_batch(
                            client,
                            args.embedding_model_name,
                            [pair["question"]],
                            task_type="RETRIEVAL_QUERY",
                            output_dimensionality=args.embedding_dimensions,
                            max_retries=args.max_retries,
                            retry_backoff_seconds=args.retry_backoff_seconds,
                        )[0]
                        if args.request_interval_seconds > 0:
                            time.sleep(args.request_interval_seconds)
                    ranked = retrieve(
                        pair["question"], query_embeddings[pair["pair_id"]], documents,
                        max(args.top_k, 10), args.lexical_weight
                    )
                    retrieved = ranked[:args.top_k]
                    raw_answer, parsed_answer, parse_error = generate_answer(
                        client, args.generator_model_name, pair["question"], retrieved,
                        args.max_tokens, args.max_retries, args.retry_backoff_seconds,
                    )
                    if args.request_interval_seconds > 0:
                        time.sleep(args.request_interval_seconds)
                    target = pair.get("metadata", {}).get("counterfactual") or {}
                    target_company = target.get("target_company")
                    target_paragraph = target.get("target_paragraph_index")
                    evidence_retrieved = None
                    if condition == "edited" and target_company is not None and target_paragraph is not None:
                        evidence_retrieved = any(
                            item["company"] == target_company
                            and item["paragraph_index"] == target_paragraph
                            for item in retrieved
                        )
                    citation_locations = pair.get("metadata", {}).get("edit_provenance", {}).get("evidence_locations", [])
                    citation_recall = {}
                    for cutoff in (1, 3, 5, 10):
                        if citation_locations:
                            found = {(item["company"], item["paragraph_index"]) for item in ranked[:cutoff]}
                            expected = {(item["company"], item["paragraph_index"]) for item in citation_locations}
                            citation_recall[str(cutoff)] = len(found & expected) / len(expected)
                    record = {
                        "pair_id": pair["pair_id"],
                        "original_id": pair.get("original_id"),
                        "condition": condition,
                        "question": pair["question"],
                        "reference_answer": pair["conditions"][condition].get("reference_answer", ""),
                        "retrieved_passages": retrieved,
                        "retrieval_diagnostics": {
                            "configured_top_k": args.top_k,
                            "citation_recall_at_k": citation_recall,
                            "evidence_slots_by_k": {
                                str(cutoff): evidence_slot_trace(
                                    pair["question"], pair.get("metadata", {}).get("tickers", []), ranked[:cutoff]
                                ) for cutoff in (1, 3, 5, 10)
                            },
                            "ranked_candidate_source_ids": [item["source_id"] for item in ranked[:10]],
                        },
                        "edited_evidence_retrieved": evidence_retrieved,
                        "edited_evidence_location": {
                            "company": target_company,
                            "paragraph_index": target_paragraph,
                        } if condition == "edited" else None,
                        "raw_answer": raw_answer,
                        "answer": parsed_answer,
                        "error": parse_error,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                    completed += 1
                except Exception as error:  # noqa: BLE001 - persist per-condition failures and continue
                    failure = {
                        "pair_id": pair["pair_id"],
                        "condition": condition,
                        "error_type": type(error).__name__,
                    }
                    with error_path.open("a", encoding="utf-8") as errors_file:
                        errors_file.write(json.dumps(failure) + "\n")
                    error_count += 1

    write_run_manifest(Path(args.output_path), {
        "pipeline": "paired_financial_rag",
        "frozen_pairs_path": str(Path(args.frozen_pairs)),
        "frozen_pairs_sha256": source_hash,
        "index_path": str(index_root),
        "embedding_model_name": args.embedding_model_name,
        "embedding_dimensions": args.embedding_dimensions,
        "generator_model_name": args.generator_model_name,
        "top_k": args.top_k,
        "lexical_weight": args.lexical_weight,
        "max_retries": args.max_retries,
        "retry_backoff_seconds": args.retry_backoff_seconds,
        "request_interval_seconds": args.request_interval_seconds,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "prompt_version": "evidence-only-json-diagnostic-v2",
        "seed": args.seed,
        "sample_limit": args.sample_limit,
        "requested_pair_ids": sorted(parse_example_ids(args.example_ids) or []),
        "completed_condition_count": completed,
        "error_count": error_count,
    }, [pair["pair_id"] for pair in pairs], filename="rag_manifest.json")
    print(f"Wrote {completed} condition results and {error_count} condition errors to {run_path}.")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["index", "run"], default="index")
    parser.add_argument("--frozen_pairs", default="outputs/counterfactual/frozen_pairs.json")
    parser.add_argument("--output_path", default="outputs/rag")
    parser.add_argument("--index_path", default="")
    parser.add_argument("--sample_limit", type=int, default=None)
    parser.add_argument("--example_ids", default="", help="Comma-separated stable pair IDs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--embedding_model_name", default="gemini-embedding-001")
    parser.add_argument("--embedding_dimensions", type=int, default=768)
    parser.add_argument("--generator_model_name", default="gemini-3.5-flash-lite")
    parser.add_argument("--chunk_size", type=int, default=1000, help="Maximum chunk length in characters")
    parser.add_argument("--chunk_overlap", type=int, default=100)
    parser.add_argument("--embedding_batch_size", type=int, default=16)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--lexical_weight", type=float, default=0.3)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--request_interval_seconds", type=float, default=1.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--retry_backoff_seconds", type=float, default=1.0)
    parser.add_argument("--rebuild_index", action="store_true")
    parser.add_argument("--api_key", default="", help=argparse.SUPPRESS)
    return parser


def main():
    load_local_environment()
    parser = build_parser()
    args = parser.parse_args()
    try:
        api_key = resolve_google_api_key(args.api_key)
        if not api_key:
            parser.error("No Google AI key found; set GOOGLE_API_KEY in .env or the environment.")
        pairs = read_pairs(args.frozen_pairs)
        pairs = select_pairs(pairs, args)
        if not pairs:
            parser.error("No frozen pairs were selected.")
        client = genai.Client(api_key=api_key)
        if args.stage == "index":
            build_indexes(args, parser, client, pairs)
        else:
            run_paired_inference(args, parser, client, pairs)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"RAG pipeline failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
