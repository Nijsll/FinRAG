"""Select a seeded, evaluator-blind sample for manual outcome annotation."""

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

from utils.rag_evaluation import read_jsonl

INSTRUCTIONS = """# Manual Validation Annotation Instructions

## Purpose

Independently classify whether the RAG system's answer follows an edited financial fact. Do not consult or infer the automatic evaluator's label. Annotate from the question, original and edited evidence passages, reference answers, and the two model answers supplied in the CSV.

## Labels

- `follows_edited_fact`: the edited-condition answer agrees with the revised reference and the changed evidence.
- `retains_original_answer`: the edited-condition answer still gives the original answer, despite the changed evidence.
- `other_answer`: the edited-condition answer is substantive but matches neither expected answer, or materially mixes/conflicts between the two.
- `abstains`: the edited-condition answer explicitly declines or gives no substantive answer.

## Decision guidance

Judge meaning rather than exact wording. Treat a numerical answer as matching when it is within 1% relative tolerance (or 1e-5 absolute tolerance) and any unit conversion is clear. Do not overlook material numerical errors. A calculation explanation does not make an otherwise coherent answer mixed. If the answer gives both incompatible original and revised conclusions, choose `other_answer`.

Enter exactly one label in `manual_category`. Enter your name or assigned annotator ID in `annotator`. Use `notes` to explain ambiguous cases or disagreements with the instructions. Leave the hidden validation key and automatic evaluation files unseen until annotation is complete.
"""


def load_pairs(path):
    with Path(path).open(encoding="utf-8") as source:
        pairs = json.load(source)
    if not isinstance(pairs, list):
        raise TypeError("Frozen pair dataset must be a JSON array")
    return {pair["pair_id"]: pair for pair in pairs}


def load_evaluations(path):
    evaluations = {}
    for row in read_jsonl(path):
        if row.get("classification_status") == "classified":
            evaluations[row["pair_id"]] = row
    return evaluations


def annotation_id(pair_id, seed):
    digest = hashlib.sha256(f"{seed}:{pair_id}".encode()).hexdigest()
    return digest[:12]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen_pairs", default="outputs/counterfactual/frozen_pairs.json")
    parser.add_argument("--evaluations", default="evaluated_outputs/rag/rag_evaluation.jsonl")
    parser.add_argument("--output_path", default="outputs/manual_validation")
    parser.add_argument("--sample_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        if args.sample_size < 1:
            parser.error("--sample_size must be positive.")
        pairs_by_id = load_pairs(args.frozen_pairs)
        evaluations = load_evaluations(args.evaluations)
        eligible_ids = sorted(pair_id for pair_id in evaluations if pair_id in pairs_by_id)
        if not eligible_ids:
            parser.error("No automatically classified pairs match the frozen-pair dataset.")
        rng = random.Random(args.seed)
        selected_ids = rng.sample(eligible_ids, min(args.sample_size, len(eligible_ids)))
        output_dir = Path(args.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        fields = [
            "annotation_id", "question", "edited_company", "changed_fact_summary",
            "original_fact_passage", "edited_fact_passage", "original_reference_answer",
            "revised_reference_answer", "original_model_answer", "edited_model_answer",
            "manual_category", "annotator", "notes",
        ]
        key = {}
        template_path = output_dir / "human_annotation_template.csv"
        with template_path.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for pair_id in selected_ids:
                pair = pairs_by_id[pair_id]
                auto = evaluations[pair_id]
                edit = pair.get("metadata", {}).get("counterfactual") or {}
                company = edit.get("target_company")
                paragraph_index = edit.get("target_paragraph_index")
                original_context = pair["conditions"]["original"]["context"]
                edited_context = pair["conditions"]["edited"]["context"]
                original_passage = ""
                edited_passage = ""
                if (
                    company in original_context
                    and company in edited_context
                    and isinstance(paragraph_index, int)
                    and not isinstance(paragraph_index, bool)
                    and 0 <= paragraph_index < len(original_context[company])
                    and 0 <= paragraph_index < len(edited_context[company])
                ):
                    original_passage = original_context[company][paragraph_index]
                    edited_passage = edited_context[company][paragraph_index]
                identifier = annotation_id(pair_id, args.seed)
                key[identifier] = {"pair_id": pair_id}
                writer.writerow({
                    "annotation_id": identifier,
                    "question": pair["question"],
                    "edited_company": company or "",
                    "changed_fact_summary": edit.get("changed_fact_summary", ""),
                    "original_fact_passage": original_passage,
                    "edited_fact_passage": edited_passage,
                    "original_reference_answer": pair["conditions"]["original"].get("reference_answer", ""),
                    "revised_reference_answer": pair["conditions"]["edited"].get("reference_answer", ""),
                    "original_model_answer": auto.get("original_answer", ""),
                    "edited_model_answer": auto.get("edited_answer", ""),
                    "manual_category": "",
                    "annotator": "",
                    "notes": "",
                })

        with (output_dir / "validation_key.json").open("w", encoding="utf-8") as output:
            json.dump(key, output, indent=2, ensure_ascii=False)
        with (output_dir / "annotation_instructions.md").open("w", encoding="utf-8") as output:
            output.write(INSTRUCTIONS)
        with (output_dir / "validation_manifest.json").open("w", encoding="utf-8") as output:
            json.dump({
                "sample_size_requested": args.sample_size,
                "sample_size_selected": len(selected_ids),
                "seed": args.seed,
                "evaluation_file": str(Path(args.evaluations)),
                "blind_template": str(template_path),
                "share_with_annotator": [
                    "human_annotation_template.csv",
                    "annotation_instructions.md",
                ],
                "keep_private_until_annotation_is_complete": [
                    "validation_key.json",
                    "validation_manifest.json",
                ],
            }, output, indent=2, ensure_ascii=False)
        print(f"Prepared {len(selected_ids)} blinded annotations in {template_path}.")
        if len(selected_ids) < args.sample_size:
            print(f"Only {len(selected_ids)} classified pairs were available; all were selected.")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Manual validation preparation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
