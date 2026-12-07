"""Generate, review, and freeze paired FinLFQA counterfactual examples."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from datasets import load_dataset
from google import genai
from google.genai import types

from utils.counterfactual_data import (
    assess_eligibility,
    build_candidate,
    decode_dataset_record,
    make_reviewable_pair,
    validate_edit,
)
from utils.experiment_config import (
    load_local_environment,
    parse_example_ids,
    resolve_google_api_key,
    select_examples,
    write_run_manifest,
)

EDIT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "target_company": {"type": "STRING"},
        "target_paragraph_index": {"type": "INTEGER"},
        "original_fact_text": {"type": "STRING"},
        "edited_paragraph_text": {"type": "STRING"},
        "changed_fact_summary": {"type": "STRING"},
        "revised_clauses": {"type": "ARRAY", "items": {"type": "STRING"}},
        "revised_numerical_values": {"type": "ARRAY", "items": {"type": "NUMBER"}},
        "numerical_reference": {"type": "OBJECT", "properties": {
            "input_values": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                "role": {"type": "STRING", "enum": ["baseline", "revised", "left", "right", "numerator", "denominator"]},
                "value": {"type": "NUMBER"}, "entity": {"type": "STRING"},
                "metric": {"type": "STRING"}, "unit": {"type": "STRING"},
                "period": {"type": "STRING"}, "scenario": {"type": "STRING"}},
                "required": ["role", "value", "entity", "metric", "unit", "period", "scenario"]}},
            "required_final_values": {"type": "ARRAY", "items": {"type": "NUMBER"}},
            "units": {"type": "ARRAY", "items": {"type": "STRING"}},
            "periods": {"type": "ARRAY", "items": {"type": "STRING"}},
            "sign_convention": {"type": "STRING"},
            "operation": {"type": "STRING", "enum": ["difference", "absolute_difference", "percent_change", "ratio"]}},
            "required": ["input_values", "required_final_values", "units", "periods", "sign_convention", "operation"]},
        "calculation_notes": {"type": "STRING"},
    },
    "required": [
        "target_company", "target_paragraph_index", "original_fact_text",
        "edited_paragraph_text", "changed_fact_summary", "revised_clauses",
        "revised_numerical_values", "calculation_notes", "numerical_reference",
    ],
}

# Fixed generation guidance for the direction of the edited answer.
ANSWER_COUNTERFACTUAL_INSTRUCTION = "Opposite of the correct answer"


def load_finlfqa(dataset_name, split, dataset_revision=None):
    rows = load_dataset(dataset_name, split=split, revision=dataset_revision)
    return [
        decode_dataset_record(dict(row), dataset_name, split, dataset_revision)
        for row in rows
    ]


def make_edit_prompt(record, evidence_locations, previous_proposal=None, retry_feedback=None):
    context = {
        company: [str(paragraph) for paragraph in paragraphs]
        for company, paragraphs in record["context"].items()
    }
    reference_clauses = [str(clause.get("clause", "")) for clause in record["clauses"]]
    return f"""Create one controlled counterfactual for a financial QA research dataset.

Counterfactual answer instruction: {ANSWER_COUNTERFACTUAL_INSTRUCTION}. Follow this instruction as closely as possible when updating the reference-answer clauses, while keeping the result coherent and supported by the edited fact. If the instruction is ambiguous or cannot be fully applied, use your best judgment to produce the most coherent supported answer.

Change exactly one answer-supporting fact in exactly one cited paragraph. Make the smallest plausible edit that changes a material fact. Preserve all other wording in that paragraph as much as possible, and do not change any other paragraph or the question. Do not introduce outside facts.

Update every reference-answer clause affected by the edit. Keep the same number and order of clauses. Recompute any dependent numerical results from the edited inputs, provide the financial numerical values in revised_numerical_values (excluding dates), and explain the calculation in calculation_notes. Label every numerical input with its role and source attributes. For calculations, use left minus right for difference, the absolute value of left minus right for absolute_difference, (revised minus baseline) / abs(baseline) * 100 for percent_change, and numerator / denominator for ratio. If you cannot produce a coherent edit and answer, return an empty string for edited_paragraph_text so automated validation rejects it.

The target company and paragraph index must come from evidence_locations. original_fact_text must be an exact excerpt from that paragraph. Use the same units, periods, and company identities as the source. Return only the requested schema.

Question: {record['question']}
Evidence locations (zero-based paragraph indices):
{json.dumps(evidence_locations, ensure_ascii=False)}
Company-keyed context:
{json.dumps(context, ensure_ascii=False)}
Original reference clauses:
{json.dumps(reference_clauses, ensure_ascii=False)}
""" + (f"\nPrevious proposal:\n{json.dumps(previous_proposal, ensure_ascii=False)}\n"
         f"Retry feedback (fix every listed issue without weakening evidence requirements):\n{json.dumps(retry_feedback, ensure_ascii=False)}\n"
         "Keep the question unchanged. Do not invent missing facts or citations. If no supported repair exists, return an empty edited_paragraph_text and explain why in calculation_notes.\n"
         if retry_feedback is not None else "")


def generate_edit(client, model_name, record, evidence_locations, previous_proposal=None, retry_feedback=None):
    response = client.models.generate_content(
        model=model_name,
        contents=make_edit_prompt(record, evidence_locations, previous_proposal, retry_feedback),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EDIT_SCHEMA,
            temperature=0.1,
            max_output_tokens=4096,
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response")
    proposal = json.loads(response.text)
    if not isinstance(proposal, dict):
        raise TypeError("Gemini response must be a JSON object")
    return proposal


def build_preflight_feedback(record, proposal, validation, evidence_locations):
    """Turn deterministic validator output into direct, bounded repair instructions."""
    feedback = {
        "source": "preflight_validation",
        "validation_errors": validation.get("errors", []),
        "repair_instructions": [],
    }
    for error in validation.get("errors", []):
        if error == "reported_input_missing_from_source_context":
            feedback["repair_instructions"].append(
                f"These input facts were not found in the complete source context: {validation.get('missing_inputs', validation.get('missing_input_values', []))}. "
                "Do not invent or substitute unsupported values. Use only a different fully supported answer-bearing edit, or leave edited_paragraph_text empty if the question cannot be answered from context."
            )
        elif error in {"target_is_not_annotated_answer_evidence", "original_fact_excerpt_not_found_in_target_paragraph",
                       "target_company_not_in_context", "target_paragraph_index_out_of_range"}:
            allowed = []
            for location in evidence_locations:
                company, index = location["company"], location["paragraph_index"]
                allowed.append({"company": company, "paragraph_index": index,
                                "paragraph": record["context"][company][index]})
            feedback["repair_instructions"].append(
                "Choose the target only from these annotated answer-evidence paragraphs, and copy original_fact_text exactly from that paragraph: "
                + json.dumps(allowed, ensure_ascii=False)
            )
        elif error in {"calculation_does_not_match_required_result", "required_input_role_missing",
                       "unsupported_calculation_operation", "numerical_reference_input_roles_missing",
                       "numerical_input_missing_provenance", "invalid_required_final_values",
                       "numerical_reference_missing_inputs", "invalid_structured_calculation_values",
                       "invalid_or_duplicate_numerical_input_role", "percent_change_baseline_is_zero",
                       "ratio_denominator_is_zero"}:
            feedback["calculation_diagnostic"] = validation.get("calculation_diagnostic")
            feedback["repair_instructions"].append(
                "Correct the input roles, operation, required result, revised clauses, and calculation notes so they all use the same supported values and formula. Do not copy an incorrect result into revised_numerical_values."
            )
        elif error == "edited_paragraph_missing_or_unchanged":
            feedback["repair_instructions"].append(
                "Provide one changed paragraph with a material factual edit; keep every other source paragraph and the question unchanged."
            )
        elif error in {"revised_clause_count_mismatch", "revised_clause_empty_or_invalid"}:
            feedback["repair_instructions"].append(
                f"Return exactly {len(record.get('clauses', []))} non-empty revised clauses in the original order."
            )
        elif error in {"revised_answer_did_not_change", "no_reference_clause_changed"}:
            feedback["repair_instructions"].append(
                "Update at least one reference clause to reflect the edited fact, and keep every changed claim supported by the edited context."
            )
        elif error in {"missing_changed_fact_summary", "missing_calculation_notes"}:
            feedback["repair_instructions"].append(
                "Fill in the changed-fact summary and calculation notes, including the actual supported inputs and formula where applicable."
            )
        elif error in {"revised_numerical_values_missing_or_invalid", "invalid_structured_numerical_reference",
                       "missing_numerical_sign_convention", "numerical_reference_missing_units_or_periods"}:
            feedback["repair_instructions"].append(
                "Return finite numeric values and a complete numerical reference with units, periods, and an explicit sign convention."
            )
        elif error == "edit_changed_more_than_target_paragraph":
            feedback["repair_instructions"].append(
                "Change exactly the one designated target paragraph; preserve every other paragraph byte-for-byte."
            )
    if not feedback["repair_instructions"]:
        feedback["repair_instructions"].append(
            "Correct every listed validation error while preserving the original question and evidence requirements."
        )
    return feedback


def build_reviewer_feedback(review, candidate):
    return {
        "source": "human_review",
        "reviewer_notes": review.get("notes", ""),
        "review_flags": candidate.get("validation", {}).get("review_flags", []),
        "repair_instructions": [
            "Address the reviewer notes and every review flag. Keep the question unchanged, retain source support, and do not resolve a conflict by choosing an unsupported claim."
        ],
    }


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")
        output.flush()


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
        output.flush()


def proposal_from_candidate(candidate):
    edit = candidate["edited"]["record"]["counterfactual"]
    return {
        "target_company": edit["target_company"],
        "target_paragraph_index": edit["target_paragraph_index"],
        "original_fact_text": edit["original_fact_text"],
        "edited_paragraph_text": candidate["edit_provenance"]["edited_paragraph"],
        "changed_fact_summary": edit["changed_fact_summary"],
        "calculation_notes": edit["calculation_notes"],
        "revised_clauses": candidate["edited"].get("revised_clauses", []),
        "revised_numerical_values": candidate["edited"]["record"].get("numerical_values", []),
        "numerical_reference": edit.get("numerical_reference"),
    }


def read_jsonl(path):
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}") from error
    return records


def write_review_queue(path, candidates):
    fields = [
        "pair_id", "decision", "reviewer", "notes", "question", "original_answer",
        "revised_answer", "target_company", "target_paragraph_index", "original_paragraph",
        "edited_paragraph", "changed_fact_summary", "calculation_notes", "evidence_locations",
        "original_numerical_values", "revised_numerical_values", "numerical_reference", "conflict_disposition",
        "generation_attempt", "retry_feedback",
    ]
    existing_rows = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                pair_id = (row.get("pair_id") or "").strip()
                if pair_id:
                    existing_rows[pair_id] = row
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for candidate in candidates:
            pair_id = candidate["pair_id"]
            previous_row = existing_rows.get(pair_id, {})
            row = {field: previous_row.get(field, "") for field in fields}
            edit = candidate["edited"]["record"]["counterfactual"]
            provenance = candidate["edit_provenance"]
            row.update({
                "pair_id": pair_id,
                "question": candidate["question"],
                "original_answer": candidate["original"]["reference_answer"],
                "revised_answer": candidate["edited"]["reference_answer"],
                "target_company": edit["target_company"],
                "target_paragraph_index": edit["target_paragraph_index"],
                "original_paragraph": provenance["original_paragraph"],
                "edited_paragraph": provenance["edited_paragraph"],
                "changed_fact_summary": edit["changed_fact_summary"],
                "calculation_notes": edit["calculation_notes"],
                "evidence_locations": json.dumps(provenance["evidence_locations"], ensure_ascii=False),
                "original_numerical_values": json.dumps(
                    candidate["original"]["record"].get("numerical_values"), ensure_ascii=False
                ),
                "revised_numerical_values": json.dumps(
                    candidate["edited"]["record"].get("numerical_values"), ensure_ascii=False
                ),
                "numerical_reference": json.dumps(edit.get("numerical_reference"), ensure_ascii=False),
                "generation_attempt": candidate.get("validation", {}).get("generation_attempt", 1),
                "retry_feedback": json.dumps(candidate.get("validation", {}).get("retry_feedback"), ensure_ascii=False),
            })
            if (candidate.get("validation", {}).get("retry_feedback") or {}).get("source") == "human_review":
                row.update({"decision": "", "reviewer": "", "notes": "", "conflict_disposition": ""})
            row.setdefault("decision", "")
            row.setdefault("reviewer", "")
            row.setdefault("notes", "")
            writer.writerow(row)


def run_generation(args, parser):
    if args.source_document_scope != "context":
        parser.error("This stage currently supports source_document_scope=context. Full-report ingestion is not implemented.")
    api_key = resolve_google_api_key(args.api_key)
    if not api_key:
        parser.error("No Google AI key found; set GOOGLE_API_KEY in .env or the environment, or pass --api_key.")

    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = Path(args.candidates_path) if args.candidates_path else output_dir / "candidates.jsonl"
    candidates_path.parent.mkdir(parents=True, exist_ok=True)
    attempts_path = output_dir / "edit_attempts.jsonl"
    errors_path = output_dir / "generation_errors.jsonl"

    data = load_finlfqa(args.dataset_name, args.split, args.dataset_revision)
    data = select_examples(data, args.sample_limit, parse_example_ids(args.example_ids), args.seed)
    eligibility = []
    eligible_records = []
    for record in data:
        assessed = assess_eligibility(record)
        eligibility.append({"id": str(record.get("id", "")), **assessed})
        if assessed["eligible"]:
            eligible_records.append((record, assessed))

    with (output_dir / "eligibility.json").open("w", encoding="utf-8") as output:
        json.dump(eligibility, output, indent=2, ensure_ascii=False)

    existing = read_jsonl(candidates_path)
    candidate_by_id = {candidate["original_id"]: candidate for candidate in existing}
    candidate_order = list(dict.fromkeys(candidate["original_id"] for candidate in existing))
    attempt_history = {}
    for item in read_jsonl(attempts_path):
        attempt_history.setdefault(str(item.get("original_id")), []).append(item)
    for history in attempt_history.values():
        history.sort(key=lambda item: int(item.get("attempt_number", 1)))
    queue_path = output_dir / "review_queue.csv"
    reviews = read_reviews(queue_path) if queue_path.exists() else {}
    client = genai.Client(api_key=api_key)
    retry_count = 0

    def persist_candidate(candidate):
        original_id = candidate["original_id"]
        if original_id not in candidate_by_id:
            candidate_order.append(original_id)
        candidate_by_id[original_id] = candidate
        ordered = [candidate_by_id[key] for key in candidate_order if key in candidate_by_id]
        write_jsonl(candidates_path, ordered)

    def log_attempt(record, attempt_number, triggered_by, proposal, validation, feedback):
        item = {
            "original_id": str(record["id"]),
            "pair_id": f"{args.dataset_name}@{args.dataset_revision or 'default'}:{args.split}:{record['id']}",
            "attempt_number": attempt_number,
            "triggered_by": triggered_by,
            "feedback": feedback,
            "proposal": proposal,
            "validation": {
                "valid": validation["valid"],
                "errors": validation["errors"],
                "missing_input_values": validation.get("missing_input_values", []),
                "missing_inputs": validation.get("missing_inputs", []),
                "calculation_diagnostic": validation.get("calculation_diagnostic"),
            },
        }
        append_jsonl(attempts_path, item)
        attempt_history.setdefault(str(record["id"]), []).append(item)

    def generate_and_check(record, assessed, attempt_number, triggered_by, previous_proposal=None, feedback=None):
        proposal = generate_edit(client, args.model_name, record, assessed["evidence_locations"],
                                 previous_proposal=previous_proposal, retry_feedback=feedback)
        validation = validate_edit(record, proposal)
        log_attempt(record, attempt_number, triggered_by, proposal, validation, feedback)
        if args.request_interval_seconds > 0:
            time.sleep(args.request_interval_seconds)
        if validation["valid"]:
            candidate = build_candidate(
                record, proposal, validation, args.dataset_name, args.split,
                args.model_name, assessed["evidence_locations"], args.dataset_revision,
                generation_attempt=attempt_number, retry_feedback=feedback,
            )
            persist_candidate(candidate)
            return candidate, proposal, validation
        return None, proposal, validation

    for record, assessed in eligible_records:
        original_id = str(record["id"])
        current_candidate = candidate_by_id.get(original_id)
        history = attempt_history.get(original_id, [])
        if not current_candidate and history and history[-1].get("validation", {}).get("valid"):
            recovered_proposal = history[-1]["proposal"]
            recovered_validation = validate_edit(record, recovered_proposal)
            if recovered_validation["valid"]:
                recovered_candidate = build_candidate(
                    record, recovered_proposal, recovered_validation, args.dataset_name, args.split,
                    args.model_name, assessed["evidence_locations"], args.dataset_revision,
                    generation_attempt=int(history[-1].get("attempt_number", 1)),
                    retry_feedback=history[-1].get("feedback"),
                )
                persist_candidate(recovered_candidate)
                current_candidate = recovered_candidate
        attempt_count = max(
            [int(item.get("attempt_number", 1)) for item in history]
            + ([int(current_candidate.get("validation", {}).get("generation_attempt", 1))]
               if current_candidate else [0])
        )
        review = reviews.get(current_candidate["pair_id"]) if current_candidate else None
        human_retry = bool(current_candidate and review and review["decision"] == "reject"
                           and str(review.get("reviewer", "")).strip()
                           and str(review.get("notes", "")).strip())
        if current_candidate and not human_retry:
            continue
        if attempt_count >= 2:
            continue

        try:
            if human_retry:
                previous_proposal = history[-1]["proposal"] if history else proposal_from_candidate(current_candidate)
                feedback = build_reviewer_feedback(review, current_candidate)
                attempt_number = attempt_count + 1
                triggered_by = "human_review"
            elif history:
                previous_proposal = history[-1]["proposal"]
                previous_validation = validate_edit(record, previous_proposal)
                recorded_errors = history[-1].get("validation", {}).get("errors", [])
                previous_validation["errors"] = list(dict.fromkeys(
                    previous_validation.get("errors", []) + recorded_errors
                ))
                feedback = build_preflight_feedback(record, previous_proposal, previous_validation,
                                                    assessed["evidence_locations"])
                attempt_number = attempt_count + 1
                triggered_by = "preflight"
            else:
                previous_proposal = None
                feedback = None
                attempt_number = 1
                triggered_by = "initial_generation"

            candidate, proposal, validation = generate_and_check(
                record, assessed, attempt_number, triggered_by, previous_proposal, feedback
            )
            retry_count += int(attempt_number == 2)
            if candidate or attempt_number == 2:
                continue

            # One automatic repair attempt for a deterministic preflight rejection.
            retry_feedback = build_preflight_feedback(record, proposal, validation,
                                                      assessed["evidence_locations"])
            generate_and_check(record, assessed, 2, "preflight", proposal, retry_feedback)
            retry_count += 1
        except Exception as error:  # noqa: BLE001 - isolate one item and continue the batch
            append_jsonl(errors_path, {
                "original_id": original_id,
                "error_type": type(error).__name__,
            })

    valid_candidates = [candidate for candidate in candidate_by_id.values()
                        if candidate.get("validation", {}).get("automated_checks_passed")]
    selected_ids = {str(record["id"]) for record in data}
    retry_count = sum(
        max(int(item.get("attempt_number", 1)) for item in history) - 1
        for original_id, history in attempt_history.items()
        if original_id in selected_ids and history
    )
    write_review_queue(output_dir / "review_queue.csv", valid_candidates)
    write_run_manifest(output_dir, {
        "pipeline": "counterfactual_dataset_generation",
        "dataset_name": args.dataset_name,
        "split": args.split,
        "dataset_revision": args.dataset_revision,
        "source_document_scope": args.source_document_scope,
        "model_name": args.model_name,
        "seed": args.seed,
        "sample_limit": args.sample_limit,
        "requested_example_ids": sorted(parse_example_ids(args.example_ids) or []),
        "selected_record_ids": [str(record["id"]) for record in data],
        "eligible_record_count": len(eligible_records),
        "valid_candidate_count": len(valid_candidates),
        "retry_count": retry_count,
        "max_proposal_attempts_per_question": 2,
    }, [record["id"] for record in data], filename="preparation_manifest.json")
    print(f"Selected {len(data)} examples; {len(eligible_records)} eligible; {len(valid_candidates)} candidates ready for review.")
    print(f"Review candidate pairs in {output_dir / 'review_queue.csv'} before freezing the dataset.")


def read_reviews(path):
    reviews = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            pair_id = (row.get("pair_id") or "").strip()
            if not pair_id:
                continue
            if pair_id in reviews:
                raise ValueError(f"Duplicate review for pair {pair_id}")
            decision = (row.get("decision") or "").strip().lower()
            if decision not in {"", "approve", "reject"}:
                raise ValueError(f"Invalid decision {decision!r} for pair {pair_id}")
            reviews[pair_id] = {
                "decision": decision,
                "reviewer": (row.get("reviewer") or "").strip(),
                "notes": (row.get("notes") or "").strip(),
                "conflict_disposition": (row.get("conflict_disposition") or "").strip().lower(),
            }
    return reviews


def run_freeze(args, parser):
    candidates_path = Path(args.candidates_path or Path(args.output_path) / "candidates.jsonl")
    reviews_path = Path(args.review_csv or Path(args.output_path) / "review_queue.csv")
    if not candidates_path.exists():
        parser.error(f"Candidate file does not exist: {candidates_path}")
    if not reviews_path.exists():
        parser.error(f"Review file does not exist: {reviews_path}")
    candidates = read_jsonl(candidates_path)
    reviews = read_reviews(reviews_path)
    attempts_by_id = {}
    for attempt in read_jsonl(Path(args.output_path) / "edit_attempts.jsonl"):
        attempts_by_id.setdefault(str(attempt.get("original_id")), []).append(attempt)
    approved = []
    rejected_ids = []
    unreviewed_ids = []
    review_log = []
    for candidate in candidates:
        pair_id = candidate["pair_id"]
        review = reviews.get(pair_id, {"decision": "", "reviewer": "", "notes": ""})
        if not candidate.get("validation", {}).get("automated_checks_passed"):
            review_log.append({"pair_id": pair_id, **review, "status": "failed_automated_checks"})
        elif review["decision"] == "approve" and review["reviewer"] and (
            not candidate.get("validation", {}).get("review_flags")
            or review.get("conflict_disposition") in {"resolved", "related_metric"}
        ):
            approved.append(make_reviewable_pair(candidate))
            review_log.append({"pair_id": pair_id, **review, "status": "approved"})
        elif review["decision"] == "reject":
            rejected_ids.append(pair_id)
            attempt_count = max(
                [int(item.get("attempt_number", 1)) for item in attempts_by_id.get(str(candidate.get("original_id")), [])]
                + [int(candidate.get("validation", {}).get("generation_attempt", 1))]
            )
            if attempt_count >= 2:
                status = "rejected_retry_exhausted"
            elif not review.get("reviewer") or not review.get("notes"):
                status = "rejected_missing_feedback"
            else:
                status = "rejected_retry_available"
            review_log.append({"pair_id": pair_id, **review, "status": status,
                               "attempt_count": attempt_count,
                               "next_action": "rerun generation stage to send reviewer feedback once" if status == "rejected_retry_available" else None})
        else:
            unreviewed_ids.append(pair_id)
            status = "conflict_disposition_required" if candidate.get("validation", {}).get("review_flags") and review["decision"] == "approve" else "unreviewed_or_missing_reviewer"
            review_log.append({"pair_id": pair_id, **review, "status": status,
                               "review_flags": candidate.get("validation", {}).get("review_flags", [])})

    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = output_dir / "frozen_pairs.json"
    with frozen_path.open("w", encoding="utf-8") as output:
        json.dump(approved, output, indent=2, ensure_ascii=False)
    with (output_dir / "review_audit.json").open("w", encoding="utf-8") as output:
        json.dump(review_log, output, indent=2, ensure_ascii=False)
    with (output_dir / "freeze_manifest.json").open("w", encoding="utf-8") as output:
        json.dump({
            "schema_version": "finrag-counterfactual-v1",
            "approved_count": len(approved),
            "rejected_pair_ids": rejected_ids,
            "unreviewed_pair_ids": unreviewed_ids,
            "retryable_rejected_pair_ids": [row["pair_id"] for row in review_log
                                             if row.get("status") == "rejected_retry_available"],
            "frozen_dataset": str(frozen_path),
        }, output, indent=2, ensure_ascii=False)
    print(f"Froze {len(approved)} approved pairs; {len(rejected_ids)} rejected and {len(unreviewed_ids)} pending review.")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["generate", "freeze"], default="generate")
    parser.add_argument("--dataset_name", default="Dragongon/FinLFQA")
    parser.add_argument("--split", default="test")
    parser.add_argument("--dataset_revision", default=None,
                        help="Optional Hugging Face dataset revision for reproducibility")
    parser.add_argument("--output_path", default="outputs/counterfactual")
    parser.add_argument("--source_document_scope", choices=["context", "full_reports"], default="context")
    parser.add_argument("--sample_limit", type=int, default=None)
    parser.add_argument("--example_ids", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_name", default="gemini-3.5-flash-lite")
    parser.add_argument("--api_key", default="", help=argparse.SUPPRESS)
    parser.add_argument("--request_interval_seconds", type=float, default=1.0)
    parser.add_argument("--candidates_path", default="")
    parser.add_argument("--review_csv", default="")
    return parser


def main():
    load_local_environment()
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.stage == "generate":
            run_generation(args, parser)
        else:
            run_freeze(args, parser)
    except (OSError, ValueError) as error:
        print(f"Preparation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
