"""Statistical and manual-validation analysis for paired counterfactual outcomes."""

import csv
import json
import math
import random
from collections import Counter
from datetime import date
from pathlib import Path

from utils.rag_evaluation import CATEGORIES, read_jsonl


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return None
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def proportion(successes, total):
    return successes / total if total else None


def category_summary(rows):
    counts = Counter(row.get("category") for row in rows)
    total = len(rows)
    return {
        "n": total,
        "counts": {category: counts.get(category, 0) for category in CATEGORIES},
        "rates": {
            category: proportion(counts.get(category, 0), total)
            for category in CATEGORIES
        },
        "wilson_95_ci": {
            category: wilson_interval(counts.get(category, 0), total)
            for category in CATEGORIES
        },
    }


def _quantile(sorted_values, probability):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def bootstrap_mean_ci(values, seed, iterations=10000):
    if not values:
        return None
    rng = random.Random(seed)
    size = len(values)
    estimates = [
        sum(values[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(iterations)
    ]
    estimates.sort()
    return [_quantile(estimates, 0.025), _quantile(estimates, 0.975)]


def exact_binomial_two_sided(successes, trials):
    if trials == 0:
        return None
    tail = min(successes, trials - successes)
    probability = sum(math.comb(trials, i) for i in range(tail + 1)) / (2 ** trials)
    return min(1.0, 2 * probability)


def mcnemar_exact(discordant_edited_only, discordant_original_only):
    n = discordant_edited_only + discordant_original_only
    return exact_binomial_two_sided(discordant_edited_only, n)


def primary_paired_analysis(rows, seed, bootstrap_iterations):
    valid = []
    excluded = Counter()
    for row in rows:
        if row.get("classification_status") != "classified":
            excluded[row.get("classification_status", "unknown")] += 1
            continue
        labels = row.get("judge_labels") or {}
        original_correct = labels.get("original_answer_matches_original_reference")
        edited_follows = row.get("category") == "follows_edited_fact"
        if not isinstance(original_correct, bool):
            excluded["missing_original_reference_judgment"] += 1
            continue
        valid.append((original_correct, edited_follows))

    n00 = n01 = n10 = n11 = 0
    differences = []
    for original_correct, edited_follows in valid:
        if original_correct and edited_follows:
            n11 += 1
        elif original_correct and not edited_follows:
            n10 += 1
        elif not original_correct and edited_follows:
            n01 += 1
        else:
            n00 += 1
        differences.append(int(edited_follows) - int(original_correct))

    n = len(valid)
    edited_successes = sum(int(edited) for _, edited in valid)
    original_successes = sum(int(original) for original, _ in valid)
    follows = sum(edited for _, edited in valid)
    retains = sum(row.get("category") == "retains_original_answer" for row in rows
                  if row.get("classification_status") == "classified")
    return {
        "primary_endpoint": (
            "Paired difference between edited-condition answers matching the revised reference "
            "and original-condition answers matching the original reference."
        ),
        "eligible_complete_pairs": n,
        "excluded_pairs_by_reason": dict(excluded),
        "original_reference_match_rate": proportion(original_successes, n),
        "original_reference_match_wilson_95_ci": wilson_interval(original_successes, n),
        "edited_revised_reference_match_rate": proportion(edited_successes, n),
        "edited_revised_reference_match_wilson_95_ci": wilson_interval(edited_successes, n),
        "paired_rate_difference_edited_minus_original": proportion(edited_successes, n)
        - proportion(original_successes, n) if n else None,
        "paired_rate_difference_bootstrap_95_ci": bootstrap_mean_ci(
            differences, seed, bootstrap_iterations
        ),
        "paired_transition_table": {
            "original_wrong_edited_not_following": n00,
            "original_wrong_edited_following": n01,
            "original_correct_edited_not_following": n10,
            "original_correct_edited_following": n11,
        },
        "mcnemar_exact_two_sided_p": mcnemar_exact(n01, n10),
        "mcnemar_discordant_edited_only": n01,
        "mcnemar_discordant_original_only": n10,
        "secondary_follow_vs_retain_sign_test": {
            "n_following_edited_fact": follows,
            "n_retaining_original_answer": retains,
            "two_sided_exact_binomial_p": exact_binomial_two_sided(follows, follows + retains),
            "interpretation": "Exploratory comparison among edited answers classified as following or retaining.",
        },
    }


def write_market_cap_template(frozen_pairs_path, output_path):
    with Path(frozen_pairs_path).open(encoding="utf-8") as source:
        pairs = json.load(source)
    fields = ["pair_id", "ticker", "report_date", "market_cap_date", "market_cap", "source"]
    with Path(output_path).open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for pair in pairs:
            for ticker in pair.get("conditions", {}).get("original", {}).get("context", {}):
                writer.writerow({
                    "pair_id": pair["pair_id"],
                    "ticker": ticker,
                    "report_date": "",
                    "market_cap_date": "",
                    "market_cap": "",
                    "source": "",
                })
    return len(pairs)


def load_market_caps(path, max_staleness_days):
    caps = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            pair_id = (row.get("pair_id") or "").strip()
            ticker = (row.get("ticker") or "").strip()
            report_date = date.fromisoformat((row.get("report_date") or "").strip())
            market_cap_date = date.fromisoformat((row.get("market_cap_date") or "").strip())
            amount = float(row["market_cap"])
            source_name = (row.get("source") or "").strip()
            if not pair_id or not ticker or amount <= 0 or not math.isfinite(amount) or not source_name:
                raise ValueError(f"Invalid market-cap row for {pair_id}/{ticker}")
            age_days = (report_date - market_cap_date).days
            if age_days < 0 or age_days > max_staleness_days:
                raise ValueError(
                    f"{ticker} market-cap date must be on/before report date and within "
                    f"{max_staleness_days} days ({pair_id})"
                )
            key = (pair_id, ticker)
            if key in caps:
                raise ValueError(f"Duplicate market-cap row for {pair_id}/{ticker}")
            caps[key] = {
                "market_cap": amount,
                "report_date": report_date.isoformat(),
                "market_cap_date": market_cap_date.isoformat(),
                "market_cap_source": source_name,
                "market_cap_age_days": age_days,
            }
    return caps


def fisher_exact_two_sided(a, b, c, d):
    row_one = a + b
    col_one = a + c
    total = a + b + c + d
    low = max(0, row_one - (total - col_one))
    high = min(row_one, col_one)

    def log_choose(n, k):
        if k < 0 or k > n:
            return float("-inf")
        return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

    def log_probability(x):
        return (
            log_choose(col_one, x)
            + log_choose(total - col_one, row_one - x)
            - log_choose(total, row_one)
        )

    observed = log_probability(a)
    p_value = 0.0
    for x in range(low, high + 1):
        log_p = log_probability(x)
        if log_p <= observed + 1e-12:
            p_value += math.exp(log_p)
    return min(1.0, p_value)


def company_size_analysis(rows, pairs_by_id, caps, seed, bootstrap_iterations, minimum_group_n):
    classified_by_id = {row["pair_id"]: row for row in rows if row.get("classification_status") == "classified"}
    groups = {"larger": [], "smaller": []}
    exclusions = Counter()
    linked = []
    for pair_id, result in classified_by_id.items():
        pair = pairs_by_id.get(pair_id)
        if not pair:
            exclusions["pair_not_in_frozen_dataset"] += 1
            continue
        context = pair.get("conditions", {}).get("original", {}).get("context", {})
        tickers = list(context)
        edit = pair.get("metadata", {}).get("counterfactual") or {}
        target = edit.get("target_company")
        if len(tickers) != 2 or target not in tickers:
            exclusions["missing_or_ambiguous_target_company"] += 1
            continue
        peer = tickers[1] if tickers[0] == target else tickers[0]
        target_cap = caps.get((pair_id, target))
        peer_cap = caps.get((pair_id, peer))
        if not target_cap or not peer_cap:
            exclusions["missing_market_cap_linkage"] += 1
            continue
        if target_cap["market_cap"] == peer_cap["market_cap"]:
            exclusions["market_cap_tie"] += 1
            continue
        group = "larger" if target_cap["market_cap"] > peer_cap["market_cap"] else "smaller"
        groups[group].append(result)
        linked.append({
            "pair_id": pair_id,
            "edited_company": target,
            "peer_company": peer,
            "target_market_cap": target_cap,
            "peer_market_cap": peer_cap,
            "edited_company_size_group": group,
            "outcome": result["category"],
        })

    summary = {
        "grouping_rule": "Larger/smaller is relative to the two companies in each pair, using report-date market capitalization; the edited evidence company determines the group.",
        "market_cap_date_policy": "Use an observation on or before the report date, no more than the configured staleness limit.",
        "linked_pair_count": len(linked),
        "excluded_pairs_by_reason": dict(exclusions),
        "minimum_group_n_for_inference": minimum_group_n,
        "groups": {},
        "linked_pairs": linked,
    }
    rates = {}
    for name, group_rows in groups.items():
        follows = sum(row.get("category") == "follows_edited_fact" for row in group_rows)
        n = len(group_rows)
        rates[name] = proportion(follows, n)
        summary["groups"][name] = {
            "n": n,
            "outcome_counts": dict(Counter(row["category"] for row in group_rows)),
            "follows_edited_fact_count": follows,
            "follows_edited_fact_rate": rates[name],
            "follows_edited_fact_wilson_95_ci": wilson_interval(follows, n),
        }
    enough_data = all(len(groups[name]) >= minimum_group_n for name in groups)
    summary["inference_status"] = "tested" if enough_data else "descriptive_only_insufficient_group_size"
    if enough_data:
        large_follow = summary["groups"]["larger"]["follows_edited_fact_count"]
        large_n = len(groups["larger"])
        small_follow = summary["groups"]["smaller"]["follows_edited_fact_count"]
        small_n = len(groups["smaller"])
        summary["larger_minus_smaller_follow_rate_difference"] = rates["larger"] - rates["smaller"]
        summary["larger_vs_smaller_fisher_exact_two_sided_p"] = fisher_exact_two_sided(
            large_follow, large_n - large_follow, small_follow, small_n - small_follow
        )
        rng = random.Random(seed)
        bootstrap_differences = []
        for _ in range(bootstrap_iterations):
            large_sample = [groups["larger"][rng.randrange(large_n)] for _ in range(large_n)]
            small_sample = [groups["smaller"][rng.randrange(small_n)] for _ in range(small_n)]
            bootstrap_differences.append(
                sum(row["category"] == "follows_edited_fact" for row in large_sample) / large_n
                - sum(row["category"] == "follows_edited_fact" for row in small_sample) / small_n
            )
        bootstrap_differences.sort()
        summary["larger_minus_smaller_bootstrap_95_ci"] = [
            _quantile(bootstrap_differences, 0.025),
            _quantile(bootstrap_differences, 0.975),
        ]
    else:
        summary["inference_note"] = "Following the proposal, report group rates descriptively or omit the comparison when either group is too small."
    return summary


def _manual_scores(manual_labels, auto_labels):
    confusion = {manual: {auto: 0 for auto in CATEGORIES} for manual in CATEGORIES}
    n = len(manual_labels)
    correct = sum(manual == auto for manual, auto in zip(manual_labels, auto_labels))
    manual_counts = Counter(manual_labels)
    auto_counts = Counter(auto_labels)
    expected = (
        sum(manual_counts[label] * auto_counts[label] for label in CATEGORIES) / (n * n)
        if n else None
    )
    agreement = proportion(correct, n)
    kappa = ((agreement - expected) / (1 - expected)) if n and expected != 1 else None
    for manual, auto in zip(manual_labels, auto_labels):
        confusion[manual][auto] += 1
    per_category = {}
    for category in CATEGORIES:
        true_positive = confusion[category][category]
        predicted = sum(confusion[manual][category] for manual in CATEGORIES)
        actual = sum(confusion[category].values())
        precision = proportion(true_positive, predicted)
        recall = proportion(true_positive, actual)
        f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
        per_category[category] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": actual,
        }
    return {
        "n_annotated": n,
        "exact_agreement": agreement,
        "cohen_kappa_evaluator_vs_annotator": kappa,
        "confusion_matrix_manual_rows_evaluator_columns": confusion,
        "per_category": per_category,
    }


def compare_manual_labels(manual_csv, key_path, evaluation_path, output_dir):
    with Path(key_path).open(encoding="utf-8") as source:
        key = json.load(source)
    auto_rows = {row["pair_id"]: row for row in read_jsonl(evaluation_path)}
    manual_rows = {}
    with Path(manual_csv).open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            identifier = (row.get("annotation_id") or "").strip()
            if not identifier:
                continue
            if identifier in manual_rows:
                raise ValueError(f"Duplicate manual annotation ID: {identifier}")
            manual_rows[identifier] = row

    records = []
    missing_or_invalid = 0
    for identifier, row in manual_rows.items():
        manual = (row.get("manual_category") or "").strip().lower()
        pair_id = key.get(identifier, {}).get("pair_id")
        auto = auto_rows.get(pair_id, {}) if pair_id else {}
        auto_label = auto.get("category")
        if manual not in CATEGORIES or auto_label not in CATEGORIES:
            missing_or_invalid += 1
            continue
        records.append((identifier, pair_id, manual, auto_label, row, auto))

    scores = _manual_scores(
        [item[2] for item in records],
        [item[3] for item in records],
    )
    scores["missing_or_invalid_manual_rows"] = missing_or_invalid
    scores["note"] = "Cohen's kappa here treats the automatic evaluator as the second rater; it is not inter-annotator reliability."

    review_path = Path(output_dir) / "disagreement_review.jsonl"
    with review_path.open("w", encoding="utf-8") as output:
        for _, pair_id, manual, auto_label, manual_row, auto_row in records:
            if manual == auto_label:
                continue
            output.write(json.dumps({
                "pair_id": pair_id,
                "manual_category": manual,
                "automatic_category": auto_label,
                "annotator": manual_row.get("annotator", ""),
                "manual_notes": manual_row.get("notes", ""),
                "automatic_rationale": auto_row.get("rationale", ""),
                "original_answer": auto_row.get("original_answer", ""),
                "edited_answer": auto_row.get("edited_answer", ""),
                "edited_evidence_retrieved": auto_row.get("edited_evidence_retrieved"),
                "adjudicated_category": "",
                "adjudication_notes": "",
            }, ensure_ascii=False) + "\n")
    return scores, review_path


def countermem_comparison_rows():
    return [
        ["Study setting", "FinLFQA financial QA context", "", "Compare domain and task scope."],
        ["Evidence intervention", "One answer-supporting context paragraph is edited; answer reference is revised.", "", "Compare intervention size, realism, and validation."],
        ["Corpus and retrieval", "FinLFQA-provided context passages; Gemini embeddings and hybrid dense/lexical retrieval.", "", "Compare corpus, retriever, chunking, and retrieval controls."],
        ["Paired conditions", "Same question and generator run on original and edited contexts.", "", "Compare pairing and controlled variables."],
        ["Generator", "Gemini model configured in the RAG run manifest.", "", "Record the exact model and decoding setup in each study."],
        ["Primary outcomes", "Follows edited fact, retains original answer, other answer, abstains.", "", "Align category definitions before comparing rates."],
        ["Retrieval reachability", "Logged per edited pair; outcomes can be stratified by target evidence retrieval.", "", "Check whether the other study conditions on retrieved evidence."],
        ["Human validation", "Seeded blind sample with evaluator/annotator confusion and disagreement review.", "", "Compare annotator count, sample size, and agreement method."],
        ["Statistical analysis", "Paired reference-match transition, exact McNemar test, effect size and bootstrap interval.", "", "Avoid direct score comparisons if tests or datasets differ."],
    ]
