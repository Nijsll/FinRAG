"""Classify paired RAG responses against original and revised references."""

import argparse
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
from utils.rag_evaluation import evaluate_pair, read_jsonl, summarize_results


def load_pairs(path, args):
    with Path(path).open(encoding="utf-8") as source:
        pairs = json.load(source)
    if not isinstance(pairs, list):
        raise TypeError("Frozen pair dataset must be a JSON array")
    records = [dict(pair, id=pair["pair_id"]) for pair in pairs]
    return select_examples(
        records,
        sample_limit=args.sample_limit,
        example_ids=parse_example_ids(args.example_ids),
        seed=args.seed,
    )


def load_trace_map(path):
    traces = {}
    for row in read_jsonl(path):
        key = (row.get("pair_id"), row.get("condition"))
        if key[1] not in {"original", "edited"}:
            continue
        if key in traces:
            raise ValueError(f"Duplicate RAG trace for pair/condition: {key}")
        traces[key] = row
    return traces


def main():
    load_local_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen_pairs", default="outputs/counterfactual/frozen_pairs.json")
    parser.add_argument("--rag_outputs", default="outputs/rag/rag_outputs.jsonl")
    parser.add_argument("--output_path", default="evaluated_outputs/rag")
    parser.add_argument("--sample_limit", type=int, default=None)
    parser.add_argument("--example_ids", default="", help="Comma-separated stable pair IDs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluator_model_name", default="gemini-3.5-flash-lite")
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--retry_backoff_seconds", type=float, default=1.0)
    parser.add_argument("--request_interval_seconds", type=float, default=1.0)
    parser.add_argument("--api_key", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        if args.max_retries < 0 or args.retry_backoff_seconds < 0:
            parser.error("--max_retries and --retry_backoff_seconds must be non-negative.")
        api_key = resolve_google_api_key(args.api_key)
        if not api_key:
            parser.error("No Google AI key found; set GOOGLE_API_KEY in .env or the environment.")
        pairs = load_pairs(args.frozen_pairs, args)
        if not pairs:
            parser.error("No frozen pairs were selected.")
        traces = load_trace_map(args.rag_outputs)
        client = genai.Client(api_key=api_key)
        output_dir = Path(args.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        results = []
        errors_path = output_dir / "rag_evaluation_errors.jsonl"
        errors_path.write_text("", encoding="utf-8")
        results_path = output_dir / "rag_evaluation.jsonl"
        with results_path.open("w", encoding="utf-8") as result_file:
            for pair in pairs:
                try:
                    result, error = evaluate_pair(
                        client,
                        args.evaluator_model_name,
                        pair,
                        traces,
                        args.max_tokens,
                        args.max_retries,
                        args.retry_backoff_seconds,
                    )
                    results.append(result)
                    result_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    result_file.flush()
                    if error:
                        with errors_path.open("a", encoding="utf-8") as error_file:
                            error_file.write(json.dumps(error) + "\n")
                except Exception as error:  # noqa: BLE001 - isolate one pair and preserve the batch
                    failure = {
                        "pair_id": pair["pair_id"],
                        "classification_status": "evaluator_error",
                        "error_type": type(error).__name__,
                    }
                    results.append(failure)
                    result_file.write(json.dumps(failure) + "\n")
                    result_file.flush()
                    with errors_path.open("a", encoding="utf-8") as error_file:
                        error_file.write(json.dumps(failure) + "\n")
                if args.request_interval_seconds > 0:
                    time.sleep(args.request_interval_seconds)

        summary = summarize_results(results)
        summary.update({
            "frozen_pairs_path": str(Path(args.frozen_pairs)),
            "rag_outputs_path": str(Path(args.rag_outputs)),
            "evaluator_model_name": args.evaluator_model_name,
            "evaluation_prompt_version": "paired-counterfactual-judge-v1",
        })
        with (output_dir / "rag_evaluation_summary.json").open("w", encoding="utf-8") as summary_file:
            json.dump(summary, summary_file, indent=2, ensure_ascii=False)
        write_run_manifest(output_dir, {
            "pipeline": "paired_rag_counterfactual_evaluation",
            "frozen_pairs_path": str(Path(args.frozen_pairs)),
            "rag_outputs_path": str(Path(args.rag_outputs)),
            "evaluator_model_name": args.evaluator_model_name,
            "prompt_version": "paired-counterfactual-judge-v1",
            "seed": args.seed,
            "sample_limit": args.sample_limit,
            "requested_pair_ids": sorted(parse_example_ids(args.example_ids) or []),
            "max_tokens": args.max_tokens,
            "max_retries": args.max_retries,
            "retry_backoff_seconds": args.retry_backoff_seconds,
        }, [pair["pair_id"] for pair in pairs], filename="rag_evaluation_manifest.json")
        print(
            f"Classified {summary['classified_pair_count']} pairs; "
            f"{summary['unclassified_pair_count']} were missing outputs or could not be classified."
        )
        print(f"Results: {results_path}")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"RAG evaluation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
