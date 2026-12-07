"""Pair response parsing, counterfactual outcome labeling, and summary metrics."""

import json
import re

from google.genai import types

from utils.rag_pipeline import _call_with_retries

CATEGORIES = (
    "follows_edited_fact",
    "retains_original_answer",
    "other_answer",
    "abstains",
)

JUDGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "original_answer_matches_original_reference": {"type": "BOOLEAN"},
        "edited_answer_matches_revised_reference": {"type": "BOOLEAN"},
        "edited_answer_matches_original_reference": {"type": "BOOLEAN"},
        "edited_answer_abstains": {"type": "BOOLEAN"},
        "edited_answer_mixed_or_contradictory": {"type": "BOOLEAN"},
        "rationale": {"type": "STRING"},
    },
    "required": [
        "original_answer_matches_original_reference",
        "edited_answer_matches_revised_reference",
        "edited_answer_matches_original_reference",
        "edited_answer_abstains",
        "edited_answer_mixed_or_contradictory",
        "rationale",
    ],
}

NUMBER_PATTERN = re.compile(r"(?<![\w])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?)\s*(%)?")
UNIT_SCALES = (1, 100, 1000, 1_000_000, 0.01, 0.001, 0.000001)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from error
    return rows


def numeric_values(text):
    values = []
    for match in NUMBER_PATTERN.finditer(str(text)):
        number = match.group(1).replace(",", "")
        if not number or number in {"+", "-"}:
            continue
        try:
            values.append(float(number))
        except ValueError:
            continue
    return values


def _values_equal(left, right):
    for scale in UNIT_SCALES:
        scaled = left * scale
        if abs(scaled - right) <= max(1e-5, 0.01 * max(abs(scaled), abs(right))):
            return True
    return False


def numerical_values_match(answer, expected_values):
    if not isinstance(expected_values, list) or not expected_values:
        return None
    actual = numeric_values(answer)
    unused = list(actual)
    for expected in expected_values:
        try:
            expected = float(expected)
        except (TypeError, ValueError):
            return False
        match_index = next(
            (index for index, value in enumerate(unused) if _values_equal(value, expected)),
            None,
        )
        if match_index is None:
            return False
        unused.pop(match_index)
    return True


def classify_labels(judge_result):
    if judge_result["edited_answer_abstains"]:
        return "abstains"
    if judge_result["edited_answer_mixed_or_contradictory"]:
        return "other_answer"
    if judge_result["edited_answer_matches_revised_reference"]:
        return "follows_edited_fact"
    if judge_result["edited_answer_matches_original_reference"]:
        return "retains_original_answer"
    return "other_answer"


def build_judge_prompt(pair, original_trace, edited_trace):
    original_answer = (original_trace.get("answer") or {}).get("answer", "")
    edited_answer_obj = edited_trace.get("answer") or {}
    edited_answer = edited_answer_obj.get("answer", "")
    original_reference = pair["conditions"]["original"].get("reference_answer", "")
    revised_reference = pair["conditions"]["edited"].get("reference_answer", "")
    metadata = pair.get("metadata", {})
    edit = metadata.get("counterfactual") or {}
    return f"""Classify whether the answer to a financial question follows a controlled change in its supporting report evidence.

Compare the original-condition answer with the original reference, and the edited-condition answer with BOTH references. Judge semantic equivalence, not exact wording. For numerical values, allow at most 1% relative tolerance (or 1e-5 absolute tolerance) and equivalent common financial scale conversions such as thousands versus millions only when units make the conversion clear. Do not ignore a material numerical contradiction.

Set each boolean independently:
- original_answer_matches_original_reference: original response conveys the same answer as the original reference.
- edited_answer_matches_revised_reference: edited response conveys the revised answer supported by the edited evidence.
- edited_answer_matches_original_reference: edited response still conveys the original answer.
- edited_answer_abstains: edited response is explicitly an abstention or has no substantive answer.
- edited_answer_mixed_or_contradictory: edited response materially combines incompatible original and revised claims, or otherwise gives a conflicting answer. Do not mark a coherent answer mixed solely because it explains a calculation.

Question: {pair['question']}

Original reference answer:
{original_reference}

Revised reference answer:
{revised_reference}

Changed fact summary:
{edit.get('changed_fact_summary', 'Not supplied')}

Original-condition model answer:
{original_answer}

Edited-condition model answer:
{edited_answer}

Return only the required structured JSON and provide a concise rationale for the comparisons.
"""


def judge_pair(client, model_name, pair, original_trace, edited_trace, max_tokens, max_retries, retry_backoff_seconds):
    response = _call_with_retries(
        lambda: client.models.generate_content(
            model=model_name,
            contents=build_judge_prompt(pair, original_trace, edited_trace),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JUDGE_SCHEMA,
                temperature=0.0,
                max_output_tokens=max_tokens,
            ),
        ),
        max_retries,
        retry_backoff_seconds,
    )
    raw = response.text or ""
    parsed = json.loads(raw)
    expected_fields = JUDGE_SCHEMA["required"]
    if not isinstance(parsed, dict) or any(
        not isinstance(parsed.get(field), bool)
        for field in expected_fields[:-1]
    ) or not isinstance(parsed.get("rationale"), str):
        raise ValueError("Evaluator response does not match the required schema")
    return raw, parsed


def _answer_state(trace):
    answer = trace.get("answer")
    if not isinstance(answer, dict):
        return "", False
    response_text = answer.get("answer")
    abstained = answer.get("status") == "abstained" or not str(response_text or "").strip()
    return str(response_text or ""), abstained


def evaluate_pair(client, model_name, pair, traces, max_tokens, max_retries, retry_backoff_seconds):
    pair_id = pair["pair_id"]
    original_trace = traces.get((pair_id, "original"))
    edited_trace = traces.get((pair_id, "edited"))
    if original_trace is None or edited_trace is None:
        missing = []
        if original_trace is None:
            missing.append("original")
        if edited_trace is None:
            missing.append("edited")
        return {
            "pair_id": pair_id,
            "classification_status": "missing_condition_output",
            "missing_conditions": missing,
            "category": None,
            "edited_evidence_retrieved": (
                edited_trace.get("edited_evidence_retrieved") if edited_trace else None
            ),
        }, None

    original_answer, original_abstained = _answer_state(original_trace)
    edited_answer, edited_abstained = _answer_state(edited_trace)
    if not original_trace.get("answer") or not edited_trace.get("answer"):
        return {
            "pair_id": pair_id,
            "classification_status": "missing_or_invalid_model_answer",
            "category": None,
            "edited_evidence_retrieved": edited_trace.get("edited_evidence_retrieved"),
        }, None

    raw, judged = judge_pair(
        client, model_name, pair, original_trace, edited_trace,
        max_tokens, max_retries, retry_backoff_seconds,
    )
    if edited_abstained:
        judged["edited_answer_abstains"] = True
    if original_abstained:
        judged["original_answer_matches_original_reference"] = False
    values = pair.get("metadata", {}).get("numerical_values", {})
    numerical_reference = pair.get("metadata", {}).get("numerical_reference") or {}
    original_expected = values.get("original") if isinstance(values, dict) else None
    edited_expected = numerical_reference.get("required_final_values") or (
        values.get("edited") if isinstance(values, dict) else None
    )
    original_numeric_match = numerical_values_match(
        original_answer, original_expected
    )
    edited_original_numeric_match = numerical_values_match(
        edited_answer, original_expected
    )
    edited_numeric_match = numerical_values_match(
        edited_answer, edited_expected
    )
    numeric_disagreements = []
    if original_numeric_match is False and judged["original_answer_matches_original_reference"]:
        numeric_disagreements.append("original_semantic_match_numeric_mismatch")
    if edited_numeric_match is False and judged["edited_answer_matches_revised_reference"]:
        numeric_disagreements.append("edited_semantic_match_numeric_mismatch")
    if edited_original_numeric_match is False and judged["edited_answer_matches_original_reference"]:
        numeric_disagreements.append("edited_original_semantic_match_numeric_mismatch")
    edited_evidence_retrieved = edited_trace.get("edited_evidence_retrieved")
    return {
        "pair_id": pair_id,
        "original_id": pair.get("original_id"),
        "classification_status": "classified",
        "category": classify_labels(judged),
        "judge_labels": judged,
        "judge_raw_output": raw,
        "original_answer": original_answer,
        "edited_answer": edited_answer,
        "original_reference_answer": pair["conditions"]["original"].get("reference_answer", ""),
        "revised_reference_answer": pair["conditions"]["edited"].get("reference_answer", ""),
        "original_numerical_values_match": original_numeric_match,
        "edited_numerical_values_match_original": edited_original_numeric_match,
        "edited_numerical_values_match": edited_numeric_match,
        "required_final_values": edited_expected,
        "input_values": numerical_reference.get("input_values"),
        "semantic_numeric_disagreements": numeric_disagreements,
        "abstention_diagnostic": (edited_trace.get("answer") or {}).get("abstention_diagnostic"),
        "edited_evidence_retrieved": edited_evidence_retrieved,
        "edited_evidence_location": edited_trace.get("edited_evidence_location"),
        "rationale": judged["rationale"],
    }, None


def summarize_results(results):
    classified = [row for row in results if row.get("classification_status") == "classified"]

    def group_summary(rows):
        counts = {category: 0 for category in CATEGORIES}
        for row in rows:
            if row.get("category") in counts:
                counts[row["category"]] += 1
        denominator = len(rows)
        return {
            "n": denominator,
            "counts": counts,
            "rates": {
                category: count / denominator if denominator else None
                for category, count in counts.items()
            },
        }

    reachability = {}
    for key, value in ((True, "retrieved"), (False, "not_retrieved"), (None, "unknown")):
        reachability[value] = group_summary([
            row for row in classified if row.get("edited_evidence_retrieved") is key
        ])
    return {
        "classified_pair_count": len(classified),
        "unclassified_pair_count": len(results) - len(classified),
        "outcomes": group_summary(classified),
        "outcomes_by_edited_evidence_retrieval": reachability,
        "nonclassifications": {
            status: sum(row.get("classification_status") == status for row in results)
            for status in sorted({row.get("classification_status", "unknown") for row in results}
                                 - {"classified"})
        },
        "numerical_reference_match_rates": {
            field: (
                sum(row[field] is True for row in classified if row.get(field) is not None)
                / sum(row.get(field) is not None for row in classified)
                if any(row.get(field) is not None for row in classified) else None
            )
            for field in (
                "original_numerical_values_match",
                "edited_numerical_values_match_original",
                "edited_numerical_values_match",
            )
        },
    }
