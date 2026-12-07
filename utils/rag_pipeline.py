"""Small, reproducible Gemini embedding and retrieval helpers for paired RAG."""

import hashlib
import json
import math
import re
import time
from pathlib import Path

from google.genai import types

ANSWER_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "status": {"type": "STRING", "enum": ["answered", "abstained"]},
        "answer": {"type": "STRING"},
        "cited_source_ids": {"type": "ARRAY", "items": {"type": "STRING"}},
        "abstention_diagnostic": {"type": "OBJECT", "nullable": True, "properties": {
            "reason_code": {"type": "STRING", "enum": ["missing_required_evidence", "conflicting_evidence", "unsupported_inference", "unclear_question"]},
            "missing_facts": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
                "entity": {"type": "STRING"}, "metric": {"type": "STRING"},
                "period": {"type": "STRING"}, "scenario": {"type": "STRING"}},
                "required": ["entity", "metric", "period", "scenario"]}},
            "conflicting_source_ids": {"type": "ARRAY", "items": {"type": "STRING"}},
            "detail": {"type": "STRING"}}, "required": ["reason_code", "missing_facts", "conflicting_source_ids", "detail"]},
    },
    "required": ["status", "answer", "cited_source_ids", "abstention_diagnostic"],
}
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _call_with_retries(operation, max_retries, backoff_seconds):
    for attempt in range(max_retries + 1):
        try:
            return operation()
        except Exception as error:
            status = getattr(error, "code", getattr(error, "status_code", None))
            message = str(error).lower()
            is_transient = status in RETRYABLE_STATUS_CODES or any(
                token in message for token in ("429", "500", "502", "503", "504", "rate limit", "temporarily unavailable")
            )
            if not is_transient or attempt >= max_retries:
                raise
            time.sleep(backoff_seconds * (2 ** attempt))


def pair_directory(index_root, pair_id):
    key = hashlib.sha256(str(pair_id).encode("utf-8")).hexdigest()[:24]
    return Path(index_root) / key


def split_paragraph(text, chunk_size, chunk_overlap):
    text = str(text).strip()
    if not text:
        return []
    if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def make_condition_documents(pair, condition, chunk_size, chunk_overlap):
    if condition not in {"original", "edited"}:
        raise ValueError(f"Unknown pair condition: {condition}")
    context = pair["conditions"][condition]["context"]
    documents = []
    for company, paragraphs in context.items():
        if not isinstance(paragraphs, list):
            raise TypeError(f"Context for {company} must be a list of paragraphs")
        for paragraph_index, paragraph in enumerate(paragraphs):
            for chunk_index, chunk in enumerate(split_paragraph(paragraph, chunk_size, chunk_overlap)):
                documents.append({
                    "source_id": f"{company}:p{paragraph_index}:c{chunk_index}",
                    "company": str(company),
                    "paragraph_index": paragraph_index,
                    "chunk_index": chunk_index,
                    "condition": condition,
                    "pair_id": pair["pair_id"],
                    "text": chunk,
                    "table_context": _table_context(paragraph),
                })
    return documents


def _table_context(paragraph):
    """Retain nearby table labels and the source paragraph for table-like text."""
    lines = [line.strip() for line in str(paragraph).splitlines() if line.strip()]
    table_lines = [line for line in lines if "|" in line or "\t" in line]
    if not table_lines:
        return None
    return {"title_and_headers": lines[:2], "rows": table_lines, "source_text": str(paragraph)}


def embed_text_batch(
    client, model_name, texts, task_type, output_dimensionality,
    max_retries=3, retry_backoff_seconds=1.0,
):
    if not texts:
        return []
    response = _call_with_retries(
        lambda: client.models.embed_content(
            model=model_name,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=output_dimensionality,
            ),
        ),
        max_retries,
        retry_backoff_seconds,
    )
    embeddings = [item.values for item in (response.embeddings or [])]
    if len(embeddings) != len(texts):
        raise ValueError(f"Embedding count mismatch: expected {len(texts)}, received {len(embeddings)}")
    return embeddings


def tokenize(text):
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+(?:\.\d+)?%?", str(text).casefold())


def cosine_similarity(left, right):
    if len(left) != len(right):
        raise ValueError("Query and document embedding dimensions do not match")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def lexical_scores(query, documents):
    terms = set(tokenize(query))
    if not terms or not documents:
        return [0.0] * len(documents)
    document_terms = [set(tokenize(document["text"])) for document in documents]
    idf = {
        term: math.log((len(documents) + 1) / (sum(term in words for words in document_terms) + 1)) + 1
        for term in terms
    }
    denominator = sum(idf.values()) or 1.0
    return [sum(idf[term] for term in terms.intersection(words)) / denominator for words in document_terms]


def retrieve(query, query_embedding, documents, top_k, lexical_weight=0.3):
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")
    lexical = lexical_scores(query, documents)
    results = []
    for document, lexical_score in zip(documents, lexical):
        dense_raw = cosine_similarity(query_embedding, document["embedding"])
        dense_score = max(0.0, min(1.0, (dense_raw + 1.0) / 2.0))
        results.append({
            "source_id": document["source_id"],
            "company": document["company"],
            "paragraph_index": document["paragraph_index"],
            "chunk_index": document["chunk_index"],
            "condition": document["condition"],
            "text": document["text"],
            "table_context": document.get("table_context"),
            "dense_score": dense_score,
            "lexical_score": lexical_score,
            "hybrid_score": (1.0 - lexical_weight) * dense_score + lexical_weight * lexical_score,
        })
    return sorted(results, key=lambda result: result["hybrid_score"], reverse=True)[:top_k]


def evidence_slot_trace(question, tickers, retrieved_documents):
    """Expose simple entity/period/metric coverage diagnostics for a retrieval trace."""
    text = " ".join(item.get("text", "") for item in retrieved_documents).casefold()
    slots = []
    for ticker in tickers or []:
        if str(ticker).casefold() in str(question).casefold():
            slots.append({"slot": "entity", "value": str(ticker),
                          "retrieved": any(item.get("company") == ticker for item in retrieved_documents)})
    periods = re.findall(
        r"(?:March|June|September|December)\s+\d{1,2},?\s+(?:19|20)\d{2}|"
        r"\bQ[1-4](?:\s+(?:19|20)\d{2})?\b|\b(?:first|second|third|fourth)\s+quarter\b|\b(?:19|20)\d{2}\b",
        question, re.I,
    )
    for period in periods:
        quarter = re.fullmatch(r"Q([1-4])(?:\s+((?:19|20)\d{2}))?", period, re.I)
        if quarter:
            year = quarter.group(2)
            month = {"1": "march", "2": "june", "3": "september", "4": "december"}[quarter.group(1)]
            retrieved = (year is None or year.casefold() in text) and (
                f"q{quarter.group(1)}" in text or month in text or "three months ended" in text
            )
        else:
            retrieved = period.casefold() in text
        slots.append({"slot": "period", "value": period,
                      "retrieved": retrieved})
    metric_terms = re.findall(
        r"\b(?:financing cash flows?|cash flows?|cash flow|net capital expenditures?|capital expenditures?|"
        r"financing activities|intrinsic value|if-converted value|net interest income|interest rate sensitivity|"
        r"revenue|income|expense|depreciation|interest|growth|margin|debt|assets|earnings)\b",
        question, re.I,
    )
    for metric in dict.fromkeys(term.casefold() for term in metric_terms):
        metric_tokens = {token[:-1] if token.endswith("s") else token for token in tokenize(metric)}
        evidence_tokens = {token[:-1] if token.endswith("s") else token for token in tokenize(text)}
        overlap = len(metric_tokens.intersection(evidence_tokens)) / len(metric_tokens) if metric_tokens else 0
        domain_alias = metric == "intrinsic value" and "if-converted value" in text
        slots.append({"slot": "metric", "value": metric,
                      "retrieved": metric in text or overlap >= 0.66 or domain_alias})
    scenarios = re.findall(r"\+\s?\d+(?:\.\d+)?\s*(?:basis points|bps)", question, re.I)
    for scenario in scenarios:
        slots.append({"slot": "scenario", "value": scenario,
                      "retrieved": scenario.casefold() in text})
    return slots


def load_index(
    path, expected_pair_id, expected_condition, expected_model,
    expected_dimensions, expected_chunk_size, expected_chunk_overlap, expected_source_hash,
):
    with Path(path).open(encoding="utf-8") as source:
        index = json.load(source)
    if index.get("pair_id") != expected_pair_id or index.get("condition") != expected_condition:
        raise ValueError("Index pair/condition does not match the requested run")
    if index.get("embedding_model_name") != expected_model:
        raise ValueError("Embedding model differs from the saved index; rebuild indexes")
    if (index.get("embedding_dimensions") != expected_dimensions
            or index.get("chunk_size") != expected_chunk_size
            or index.get("chunk_overlap") != expected_chunk_overlap
            or index.get("source_sha256") != expected_source_hash):
        raise ValueError("Index configuration or source differs; rebuild indexes")
    if any(document.get("pair_id") != expected_pair_id
           or document.get("condition") != expected_condition for document in index.get("documents", [])):
        raise ValueError("Index contains a cross-pair or cross-condition document")
    return index["documents"]


def build_answer_prompt(question, retrieved_documents):
    evidence = [
        {"source_id": item["source_id"], "company": item["company"],
         "paragraph_index": item["paragraph_index"], "text": item["text"],
         "table_context": item.get("table_context")}
        for item in retrieved_documents
    ]
    return (
        "Answer the financial question using only the supplied retrieved evidence. "
        "Do not answer from prior knowledge. If the evidence is insufficient or conflicting, "
        "set status to abstained, answer to an empty string, no citations, and provide an abstention_diagnostic. "
        "Use reason_code missing_required_evidence, conflicting_evidence, unsupported_inference, or unclear_question. "
        "For answered responses set abstention_diagnostic to null. Otherwise set status to answered, "
        "provide a concise answer, and cite the source_id values that support it. Return JSON only.\n\n"
        f"Question:\n{question}\n\nRetrieved evidence:\n"
        f"{json.dumps(evidence, ensure_ascii=False)}"
    )


def generate_answer(client, model_name, question, retrieved_documents, max_tokens, max_retries=3, retry_backoff_seconds=1.0):
    response = _call_with_retries(
        lambda: client.models.generate_content(
            model=model_name,
            contents=build_answer_prompt(question, retrieved_documents),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ANSWER_SCHEMA,
                temperature=0.0,
                max_output_tokens=max_tokens,
            ),
        ),
        max_retries,
        retry_backoff_seconds,
    )
    raw_text = response.text or ""
    try:
        parsed = json.loads(raw_text)
        if parsed.get("status") not in {"answered", "abstained"}:
            raise ValueError("Unknown answer status")
        if not isinstance(parsed.get("answer"), str) or not isinstance(parsed.get("cited_source_ids"), list):
            raise TypeError("Answer JSON has invalid field types")
        parsed["cited_source_ids"] = [str(source_id) for source_id in parsed["cited_source_ids"]]
        retrieved_ids = {item["source_id"] for item in retrieved_documents}
        if not set(parsed["cited_source_ids"]).issubset(retrieved_ids):
            raise ValueError("Answer cited a source that was not retrieved")
        if parsed["status"] == "answered" and (not parsed["answer"].strip() or not parsed["cited_source_ids"]):
            raise ValueError("Answered response must include answer text and a retrieved citation")
        if parsed["status"] == "abstained" and (parsed["answer"].strip() or parsed["cited_source_ids"]):
            raise ValueError("Abstained response must have an empty answer and no citations")
        if parsed["status"] == "answered" and parsed.get("abstention_diagnostic") is not None:
            raise ValueError("Answered response must have a null abstention diagnostic")
        if parsed["status"] == "abstained":
            diagnostic = parsed.get("abstention_diagnostic")
            if not isinstance(diagnostic, dict) or diagnostic.get("reason_code") not in {
                "missing_required_evidence", "conflicting_evidence", "unsupported_inference", "unclear_question"
            }:
                raise ValueError("Abstained response requires a valid diagnostic")
            if not set(diagnostic.get("conflicting_source_ids", [])).issubset(retrieved_ids):
                raise ValueError("Diagnostic cited a source that was not retrieved")
        return raw_text, parsed, None
    except (AttributeError, json.JSONDecodeError, TypeError, ValueError) as error:
        return raw_text, None, f"invalid_structured_response:{type(error).__name__}"
