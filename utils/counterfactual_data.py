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


def _context_numeric_values(text):
    pattern = r"(?<![\w.])(\((?:\$?\s*)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)|[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?)"
    values = []
    for token in re.findall(pattern, str(text)):
        parenthesized = token.startswith("(") and token.endswith(")")
        number = token.strip("() $").replace(",", "").rstrip("%")
        try:
            value = float(number)
            values.append(-abs(value) if parenthesized else value)
        except ValueError:
            continue
    return values


def calculate_numerical_reference(numerical_reference):
    """Calculate an explicitly role-labeled two-input reference, or report why it cannot be done."""
    if not isinstance(numerical_reference, dict):
        return {"valid": False, "error": "missing_structured_numerical_reference"}
    inputs = numerical_reference.get("input_values")
    if not isinstance(inputs, list) or any(not isinstance(item, dict) for item in inputs):
        return {"valid": False, "error": "numerical_reference_input_roles_missing"}
    by_role = {}
    try:
        for item in inputs:
            if any(not str(item.get(field, "")).strip() for field in ("entity", "metric", "unit", "period")):
                return {"valid": False, "error": "numerical_input_missing_provenance"}
            role = str(item.get("role", "")).strip()
            value = float(item["value"])
            if not role or role in by_role or not math.isfinite(value):
                return {"valid": False, "error": "invalid_or_duplicate_numerical_input_role"}
            by_role[role] = value
    except (KeyError, TypeError, ValueError):
        return {"valid": False, "error": "invalid_structured_calculation_values"}

    operation = numerical_reference.get("operation")
    try:
        if operation in {"difference", "absolute_difference"}:
            left, right = by_role["left"], by_role["right"]
            result = left - right if operation == "difference" else abs(left - right)
            expression = f"{left:g} - {right:g} = {result:g}" if operation == "difference" else f"|{left:g} - {right:g}| = {result:g}"
        elif operation == "percent_change":
            baseline, revised = by_role["baseline"], by_role["revised"]
            if baseline == 0:
                return {"valid": False, "error": "percent_change_baseline_is_zero"}
            result = (revised - baseline) / abs(baseline) * 100
            expression = f"({revised:g} - {baseline:g}) / |{baseline:g}| * 100 = {result:g}%"
        elif operation == "ratio":
            numerator, denominator = by_role["numerator"], by_role["denominator"]
            if denominator == 0:
                return {"valid": False, "error": "ratio_denominator_is_zero"}
            result = numerator / denominator
            expression = f"{numerator:g} / {denominator:g} = {result:g}"
        else:
            return {"valid": False, "error": "unsupported_calculation_operation"}
    except KeyError:
        return {"valid": False, "error": "required_input_role_missing"}
    return {"valid": True, "operation": operation, "calculated_value": result, "expression": expression}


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
    numerical_reference = proposal.get("numerical_reference")
    inputs = []
    missing = []
    missing_input_details = []
    if not isinstance(numerical_reference, dict):
        errors.append("missing_structured_numerical_reference")
    elif not str(numerical_reference.get("sign_convention", "")).strip():
        errors.append("missing_numerical_sign_convention")
    elif not numerical_reference.get("units") or not numerical_reference.get("periods"):
        errors.append("numerical_reference_missing_units_or_periods")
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
    calculation_diagnostic = calculate_numerical_reference(numerical_reference)
    if numerical_reference is not None:
        if not isinstance(numerical_reference, dict) or not numerical_reference.get("required_final_values"):
            errors.append("invalid_structured_numerical_reference")
        else:
            inputs = numerical_reference.get("input_values", [])
            if not isinstance(inputs, list) or not inputs:
                errors.append("numerical_reference_missing_inputs")
            else:
                if all(isinstance(item, dict) for item in inputs):
                    input_values = [item.get("value") for item in inputs]
                elif all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in inputs):
                    input_values = inputs
                    errors.append("numerical_reference_input_roles_missing")
                else:
                    input_values = []
                    errors.append("numerical_reference_missing_inputs")
                context_text = " ".join(str(p) for ticker, rows in context.items() for i, p in enumerate(rows)
                                         if ticker != company or i != paragraph_index)
                context_text += " " + edited_paragraph
                context_numbers = _context_numeric_values(context_text)
                try:
                    missing = [value for value in input_values if not any(
                        abs(float(value) - seen) <= max(1e-5, abs(float(value)) * 1e-6)
                        for seen in context_numbers
                    )]
                except (TypeError, ValueError):
                    missing = []
                missing_input_details = [item for item in inputs if isinstance(item, dict)
                                         and item.get("value") in missing]
                if missing:
                    errors.append("reported_input_missing_from_source_context")
            if not calculation_diagnostic.get("valid"):
                errors.append(calculation_diagnostic.get("error", "invalid_structured_calculation_values"))
            else:
                expected = numerical_reference.get("required_final_values", [])
                try:
                    expected = [float(value) for value in expected]
                    if not expected or any(not math.isfinite(value) for value in expected):
                        raise ValueError("required results are empty or non-finite")
                    if not any(abs(calculation_diagnostic["calculated_value"] - value) <= max(1e-5, abs(value) * 0.01) for value in expected):
                        errors.append("calculation_does_not_match_required_result")
                except (TypeError, ValueError):
                    errors.append("invalid_required_final_values")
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
        "numerical_reference": numerical_reference,
        "calculation_diagnostic": calculation_diagnostic,
        "missing_input_values": missing,
        "missing_inputs": missing_input_details,
    }


def build_candidate(record, proposal, validation, dataset_name, split, model_name, evidence_locations,
                    dataset_revision=None, generation_attempt=1, retry_feedback=None):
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
        "numerical_reference": validation.get("numerical_reference"),
    }
    edited_context_text = " ".join(str(paragraph) for paragraphs in validation["edited_context"].values() for paragraph in paragraphs)
    numerical_reference = validation.get("numerical_reference") or {}
    reference_numbers = [item.get("value") for item in numerical_reference.get("input_values", [])
                         if isinstance(item, dict)]
    context_numbers = _context_numeric_values(edited_context_text)
    missing_reference_values = [value for value in reference_numbers if not any(
        abs(float(value) - seen) <= max(1e-5, abs(float(value)) * 1e-6)
        for seen in context_numbers
    )]
    review_flags = []
    if missing_reference_values:
        review_flags.append({"code": "reference_value_not_found_in_context", "values": missing_reference_values})
    question = str(record.get("question", "")).casefold()
    if "difference" in question and not any(term in question for term in ("absolute", "signed")):
        review_flags.append({"code": "difference_sign_ambiguous_in_question"})
    if re.search(r"\b(strategy|strategies|aggressive|conservative|market perception|expansion|growth perspective)\b",
                 str(validation.get("revised_reference_answer", "")), re.I):
        review_flags.append({"code": "reference_contains_unsupported_interpretation_review"})
    metric_phrases = (
        "depreciation and amortization", "property and other taxes", "property taxes", "general taxes",
        "net interest expense", "interest expense", "interest income", "net interest income",
        "net cash used in investing activities", "net capital expenditures", "capital expenditures",
        "net cash provided by financing activities", "debt to equity ratio", "common equity ratio",
        "debt ratio", "revenue", "income", "expense", "interest", "depreciation", "assets", "liabilities",
    )
    def metric_normalize(text):
        return re.sub(r"\b(expenses|ratios|taxes|expenditures|activities)\b",
                      lambda match: {"expenses": "expense", "ratios": "ratio", "taxes": "tax",
                                     "expenditures": "expenditure", "activities": "activity"}[match.group(1)],
                      str(text).casefold())
    focus_text = metric_normalize(question + " " + str(proposal.get("changed_fact_summary", "")))
    focus_metrics = [metric for metric in metric_phrases if metric_normalize(metric) in focus_text]
    focus_metrics = sorted(set(focus_metrics), key=len, reverse=True)
    focus_metrics = [metric for metric in focus_metrics if not any(
        metric != other and metric_normalize(metric) in metric_normalize(other)
        for other in focus_metrics
    )]
    if not focus_metrics:
        focus_metrics = [metric for metric in metric_phrases[-8:] if metric in focus_text]
    relevant_companies = {proposal["target_company"]}
    relevant_companies.update(item.get("company") for item in evidence_locations if item.get("company"))
    anchor_locations = {(proposal["target_company"], proposal["target_paragraph_index"])}
    anchor_locations.update((item.get("company"), item.get("paragraph_index")) for item in evidence_locations)
    for ticker, paragraphs in validation["edited_context"].items():
        if ticker not in relevant_companies:
            continue
        claims = []
        for index, paragraph in enumerate(paragraphs):
            text = str(paragraph).casefold()
            normalized_paragraph = metric_normalize(text)
            metrics = [metric for metric in focus_metrics if metric_normalize(metric) in normalized_paragraph]
            numbers = set(re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?%?", text))
            periods = set(re.findall(r"\b(?:19|20)\d{2}\b|\b(?:first|second|third|fourth) quarter\b", text))
            for old_index, old_metrics, old_numbers, old_periods in claims:
                is_anchor_comparison = ((ticker, old_index) in anchor_locations
                                        or (ticker, index) in anchor_locations)
                if (is_anchor_comparison and set(metrics) & old_metrics and numbers and old_numbers
                        and periods and periods == old_periods and numbers != old_numbers):
                    review_flags.append({"code": "possible_cross_paragraph_metric_conflict", "company": ticker,
                                         "paragraph_indices": [old_index, index], "metrics": sorted(set(metrics) & old_metrics)})
            claims.append((index, set(metrics), numbers, periods))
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
            "review_flags": review_flags,
            "generation_attempt": generation_attempt,
            "retry_feedback": retry_feedback,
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
            "numerical_reference": candidate["edited"]["record"].get("counterfactual", {}).get("numerical_reference"),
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
