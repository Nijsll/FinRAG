"""Counterfactual FinLFQA normalization, eligibility, validation, and freezing."""

import copy
import json
import math
import re
from datetime import datetime, timezone

SCHEMA_VERSION = "finrag-counterfactual-v1"


def decode_dataset_record(record, dataset_name=None, split=None, dataset_revision=None):
    """Decode FinLFQA's JSON text fields while retaining every source field."""
    normalized = dict(record)
    for field in ("context", "clauses"):
        value = normalized.get(field)
        if isinstance(value, str):
            normalized[field] = json.loads(value)
        if not isinstance(normalized.get(field), (dict, list)):
            raise TypeError(f"Record {record.get('id')} has invalid {field!r} data")
    normalized["source_provenance"] = {
        "dataset_name": dataset_name,
        "split": split,
        "dataset_revision": dataset_revision,
        "dataset_record_id": str(record.get("id", "")),
        "source_document_scope": "context",
        "schema_version": SCHEMA_VERSION,
    }
    return normalized


def _valid_evidence_locations(record):
    context = record.get("context", {})
    clauses = record.get("clauses", [])
    locations = []
    for clause_index, clause in enumerate(clauses):
        if not isinstance(clause, dict):
            continue
        evidence = clause.get("evidence", {})
        if not isinstance(evidence, dict):
            continue
        for company, paragraph_ids in evidence.items():
            paragraphs = context.get(company)
            if not isinstance(paragraphs, list) or not isinstance(paragraph_ids, list):
                continue
            for paragraph_id in paragraph_ids:
                if isinstance(paragraph_id, int) and 0 <= paragraph_id < len(paragraphs):
                    locations.append({
                        "clause_index": clause_index,
                        "company": company,
                        "paragraph_index": paragraph_id,
                    })
    return locations


def assess_eligibility(record):
    """Return explicit inclusion status and reasons, without mutating the record."""
    reasons = []
    if not str(record.get("question", "")).strip():
        reasons.append("missing_question")
    if not str(record.get("id", "")).strip():
        reasons.append("missing_stable_id")
    if not isinstance(record.get("context"), dict) or not record["context"]:
        reasons.append("missing_company_context")
    elif any(not isinstance(paragraphs, list) or not paragraphs for paragraphs in record["context"].values()):
        reasons.append("empty_or_invalid_company_paragraphs")
    if not isinstance(record.get("clauses"), list) or not record["clauses"]:
        reasons.append("missing_reference_clauses")
    elif any(
        not isinstance(clause, dict) or not str(clause.get("clause", "")).strip()
        for clause in record["clauses"]
    ):
        reasons.append("incomplete_reference_clause")
    locations = _valid_evidence_locations(record)
    if not locations:
        reasons.append("no_valid_answer_supporting_evidence_location")
    return {
        "eligible": not reasons,
        "reasons": reasons,
        "evidence_locations": locations,
    }


def original_reference_answer(record):
    return "\n".join(
        f"{index}. {clause['clause']}"
        for index, clause in enumerate(record.get("clauses", []), start=1)
    )


def _normalized_text(value):
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def validate_edit(record, proposal):
    """Run deterministic checks and return diagnostics; semantics need human review."""
    errors = []
    context = record.get("context", {})
    company = proposal.get("target_company")
    paragraph_index = proposal.get("target_paragraph_index")
    if not isinstance(company, str) or company not in context:
        errors.append("target_company_not_in_context")
        return {"valid": False, "errors": errors}
    paragraphs = context[company]
    if not isinstance(paragraph_index, int) or not 0 <= paragraph_index < len(paragraphs):
        errors.append("target_paragraph_index_out_of_range")
        return {"valid": False, "errors": errors}

    original_paragraph = str(paragraphs[paragraph_index])
    fact_excerpt = str(proposal.get("original_fact_text", "")).strip()
    edited_paragraph = str(proposal.get("edited_paragraph_text", "")).strip()
    revised_clauses = proposal.get("revised_clauses")
    revised_numerical_values = proposal.get("revised_numerical_values")
    eligible_locations = _valid_evidence_locations(record)
    if not any(item["company"] == company and item["paragraph_index"] == paragraph_index
               for item in eligible_locations):
        errors.append("target_is_not_annotated_answer_evidence")
    if not fact_excerpt or _normalized_text(fact_excerpt) not in _normalized_text(original_paragraph):
        errors.append("original_fact_excerpt_not_found_in_target_paragraph")
    if not edited_paragraph or _normalized_text(edited_paragraph) == _normalized_text(original_paragraph):
        errors.append("edited_paragraph_missing_or_unchanged")
    if not str(proposal.get("changed_fact_summary", "")).strip():
        errors.append("missing_changed_fact_summary")
    if not str(proposal.get("calculation_notes", "")).strip():
        errors.append("missing_calculation_notes")
    if not isinstance(revised_numerical_values, list) or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in (revised_numerical_values if isinstance(revised_numerical_values, list) else [])
    ):
        errors.append("revised_numerical_values_missing_or_invalid")

    if not isinstance(revised_clauses, list) or len(revised_clauses) != len(record.get("clauses", [])):
        errors.append("revised_clause_count_mismatch")
        revised_clauses = []
    elif any(not isinstance(clause, str) or not clause.strip() for clause in revised_clauses):
        errors.append("revised_clause_empty_or_invalid")

    old_clauses = [str(item.get("clause", "")).strip() for item in record.get("clauses", [])]
    if revised_clauses and revised_clauses == old_clauses:
        errors.append("revised_answer_did_not_change")
    if revised_clauses and not any(
        _normalized_text(new) != _normalized_text(old)
        for new, old in zip(revised_clauses, old_clauses)
    ):
        errors.append("no_reference_clause_changed")

    edited_context = copy.deepcopy(context)
    if not errors:
        edited_context[company][paragraph_index] = edited_paragraph
        changed_locations = [
            (ticker, index)
            for ticker, values in edited_context.items()
            for index, text in enumerate(values)
            if text != context[ticker][index]
        ]
        if changed_locations != [(company, paragraph_index)]:
            errors.append("edit_changed_more_than_target_paragraph")

    return {
        "valid": not errors,
        "errors": errors,
        "edited_context": edited_context if not errors else None,
        "revised_reference_answer": "\n".join(
            f"{index}. {clause.strip()}" for index, clause in enumerate(revised_clauses, start=1)
        ) if not errors else None,
        "revised_numerical_values": revised_numerical_values if not errors else None,
    }


def build_candidate(record, proposal, validation, dataset_name, split, model_name, evidence_locations, dataset_revision=None):
    revision_label = dataset_revision or "default"
    pair_id = f"{dataset_name}@{revision_label}:{split}:{record['id']}"
    source = copy.deepcopy(record)
    source["source_provenance"].update({"dataset_name": dataset_name, "split": split})
    edited = copy.deepcopy(source)
    edited["context"] = validation["edited_context"]
    edited["numerical_values"] = validation["revised_numerical_values"]
    edited["counterfactual"] = {
        "target_company": proposal["target_company"],
        "target_paragraph_index": proposal["target_paragraph_index"],
        "original_fact_text": proposal["original_fact_text"],
        "changed_fact_summary": proposal["changed_fact_summary"],
        "calculation_notes": proposal["calculation_notes"],
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "pair_id": pair_id,
        "original_id": str(record["id"]),
        "question": record["question"],
        "original": {
            "record": source,
            "reference_answer": original_reference_answer(record),
        },
        "edited": {
            "record": edited,
            "reference_answer": validation["revised_reference_answer"],
            "revised_clauses": proposal["revised_clauses"],
        },
        "edit_provenance": {
            "dataset_name": dataset_name,
            "split": split,
            "dataset_revision": dataset_revision,
            "generator_model": model_name,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - retain Python 3.10 compatibility
            "source_document_scope": "context",
            "original_paragraph": record["context"][proposal["target_company"]][proposal["target_paragraph_index"]],
            "edited_paragraph": proposal["edited_paragraph_text"],
            "evidence_locations": evidence_locations,
        },
        "validation": {
            "automated_checks_passed": True,
            "checks": {"valid": validation["valid"], "errors": validation["errors"]},
            "semantic_review_required": True,
            "review_status": "pending",
        },
    }


def make_reviewable_pair(candidate):
    """Create the paired artifact shape consumed by later RAG runs."""
    return {
        "schema_version": candidate["schema_version"],
        "pair_id": candidate["pair_id"],
        "original_id": candidate["original_id"],
        "question": candidate["question"],
        "conditions": {
            "original": {
                "context": candidate["original"]["record"]["context"],
                "reference_answer": candidate["original"]["reference_answer"],
            },
            "edited": {
                "context": candidate["edited"]["record"]["context"],
                "reference_answer": candidate["edited"]["reference_answer"],
            },
        },
        "metadata": {
            "tickers": list(candidate["original"]["record"]["context"].keys()),
            "numerical_values": {
                "original": candidate["original"]["record"].get("numerical_values"),
                "edited": candidate["edited"]["record"].get("numerical_values"),
            },
            "source_clauses": candidate["original"]["record"].get("clauses"),
            "source_record_fields": {
                key: value for key, value in candidate["original"]["record"].items()
                if key not in {"context", "clauses"}
            },
            "source_provenance": candidate["original"]["record"]["source_provenance"],
            "edit_provenance": candidate["edit_provenance"],
            "counterfactual": candidate["edited"]["record"].get("counterfactual"),
        },
    }
