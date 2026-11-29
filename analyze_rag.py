"""Summarize paired outcomes, manual validation, and company-size comparisons."""

import argparse
import csv
import json
import sys
from pathlib import Path

from utils.rag_evaluation import CATEGORIES, read_jsonl
from utils.study_analysis import (
    category_summary,
    company_size_analysis,
    compare_manual_labels,
    countermem_comparison_rows,
    load_market_caps,
    primary_paired_analysis,
    write_market_cap_template,
)


def load_pairs(path):
    with Path(path).open(encoding="utf-8") as source:
        pairs = json.load(source)
    if not isinstance(pairs, list):
        raise TypeError("Frozen pair dataset must be a JSON array")
    return {pair["pair_id"]: pair for pair in pairs}


def write_outcome_table(path, summary):
    fields = ["category", "count", "rate", "wilson_95_ci_lower", "wilson_95_ci_upper"]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        outcomes = summary["outcome_distribution"]
        for category in CATEGORIES:
            interval = outcomes["wilson_95_ci"][category]
            writer.writerow({
                "category": category,
                "count": outcomes["counts"][category],
                "rate": outcomes["rates"][category],
                "wilson_95_ci_lower": interval[0] if interval else "",
                "wilson_95_ci_upper": interval[1] if interval else "",
            })


def write_countermem_worksheet(path):
    fields = ["comparison_dimension", "this_study", "CounterMem", "notes"]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        writer.writerows(countermem_comparison_rows())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", default="evaluated_outputs/rag/rag_evaluation.jsonl")
    parser.add_argument("--frozen_pairs", default="outputs/counterfactual/frozen_pairs.json")
    parser.add_argument("--output_path", default="evaluated_outputs/rag/analysis")
    parser.add_argument("--market_caps_csv", default="")
    parser.add_argument("--max_market_cap_staleness_days", type=int, default=7)
    parser.add_argument("--minimum_group_n", type=int, default=20)
    parser.add_argument("--bootstrap_iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--manual_labels", default="")
    parser.add_argument("--validation_key", default="")
    args = parser.parse_args()

    try:
        if args.bootstrap_iterations < 1 or args.minimum_group_n < 1:
            parser.error("--bootstrap_iterations and --minimum_group_n must be positive.")
        if args.max_market_cap_staleness_days < 0:
            parser.error("--max_market_cap_staleness_days must be non-negative.")
        if bool(args.manual_labels) != bool(args.validation_key):
            parser.error("Provide both --manual_labels and --validation_key to compare annotations.")

        output_dir = Path(args.output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        results = read_jsonl(args.evaluations)
        classified = [row for row in results if row.get("classification_status") == "classified"]
        outcomes = category_summary(classified)
        primary = primary_paired_analysis(results, args.seed, args.bootstrap_iterations)
        pairs_by_id = load_pairs(args.frozen_pairs)
        template_path = output_dir / "market_cap_linkage_template.csv"
        pair_count = write_market_cap_template(args.frozen_pairs, template_path)
        market_cap_results = None
        if args.market_caps_csv:
            caps = load_market_caps(args.market_caps_csv, args.max_market_cap_staleness_days)
            market_cap_results = company_size_analysis(
                results,
                pairs_by_id,
                caps,
                args.seed,
                args.bootstrap_iterations,
                args.minimum_group_n,
            )
            market_cap_results["market_caps_csv"] = str(Path(args.market_caps_csv))
            market_cap_results["maximum_market_cap_staleness_days"] = args.max_market_cap_staleness_days
        else:
            market_cap_results = {
                "status": "not_run_no_market_cap_data",
                "template_path": str(template_path),
                "template_pair_count": pair_count,
                "required_columns": [
                    "pair_id", "ticker", "report_date", "market_cap_date", "market_cap", "source"
                ],
                "market_cap_date_rule": (
                    "Use an observation on or before report_date, at most "
                    f"{args.max_market_cap_staleness_days} days earlier."
                ),
            }

        summary = {
            "analysis_status": "exploratory_automatic_labels_pending_human_validation",
            "evaluation_file": str(Path(args.evaluations)),
            "frozen_pairs_file": str(Path(args.frozen_pairs)),
            "total_evaluated_pairs": len(results),
            "classified_pairs": len(classified),
            "unclassified_pairs": len(results) - len(classified),
            "outcome_distribution": outcomes,
            "primary_paired_analysis": primary,
            "company_size_secondary_analysis": market_cap_results,
            "analysis_seed": args.seed,
            "bootstrap_iterations": args.bootstrap_iterations,
        }
        summary_path = output_dir / "analysis_summary.json"
        with summary_path.open("w", encoding="utf-8") as output:
            json.dump(summary, output, indent=2, ensure_ascii=False)
        write_outcome_table(output_dir / "outcome_rates.csv", summary)
        write_countermem_worksheet(output_dir / "countermem_comparison.csv")

        if args.manual_labels:
            manual_summary, disagreement_path = compare_manual_labels(
                args.manual_labels, args.validation_key, args.evaluations, output_dir
            )
            with (output_dir / "manual_validation_summary.json").open("w", encoding="utf-8") as output:
                json.dump(manual_summary, output, indent=2, ensure_ascii=False)
            summary["manual_validation"] = manual_summary
            summary["disagreement_review_file"] = str(disagreement_path)
            with summary_path.open("w", encoding="utf-8") as output:
                json.dump(summary, output, indent=2, ensure_ascii=False)

        print(f"Analyzed {len(classified)} classified pairs. Summary: {summary_path}")
        if not args.market_caps_csv:
            print(f"Fill market-cap linkage data in {template_path} for the secondary size analysis.")
        if args.manual_labels:
            print("Manual agreement and disagreement review artifacts were also written.")
    except (OSError, ValueError, json.JSONDecodeError, KeyError) as error:
        print(f"RAG analysis failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
