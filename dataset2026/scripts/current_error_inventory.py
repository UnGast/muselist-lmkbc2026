#!/usr/bin/env python3
"""Inventory current validation errors without creating a candidate.

This is a diagnostics-only script. It may inspect released validation labels to
measure where the current candidate loses score, but its outputs must not be
used directly as a row-selection policy for hidden/test predictions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, canonical_objects, evaluate_predictions, load_official_evaluator, read_jsonl


DEFAULT_BASELINE = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260626_award_malformed_bracket_cleanup"
    / "drop_unbalanced_bracket_short_quote_artifacts.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_current_error_inventory"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def gold_objects(row: dict[str, Any]) -> list[str]:
    objects = []
    for item in row.get("ObjectEntities", []):
        if isinstance(item, list):
            objects.append("|".join(str(alias) for alias in item))
        else:
            objects.append(str(item))
    return objects


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-n", type=int, default=80)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    ev = load_official_evaluator()
    row_scores = ev.evaluate_per_sr_pair(pred_rows, gold_rows, ev.RELATION_TYPE)
    summary = evaluate_predictions(pred_rows, gold_rows)

    pred_by_key = {(row["SubjectEntity"], row["Relation"]): canonical_objects(row) for row in pred_rows}
    gold_by_key = {(row["SubjectEntity"], row["Relation"]): gold_objects(row) for row in gold_rows}

    relation_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_details: list[dict[str, Any]] = []
    for score in row_scores:
        key = (score["SubjectEntity"], score["Relation"])
        preds = pred_by_key.get(key, [])
        gold = gold_by_key.get(key, [])
        detail = {
            "SubjectEntity": score["SubjectEntity"],
            "Relation": score["Relation"],
            "f1": score["f1"],
            "p": score["p"],
            "r": score["r"],
            "tp": score["tp"],
            "pred_count": score["total_pred"],
            "gold_count": score["total_gt"],
            "pred_empty": int(score["total_pred"] == 0),
            "gold_empty": int(score["total_gt"] == 0),
            "has_false_positive_pressure": int(score["total_pred"] > score["tp"]),
            "has_false_negative_pressure": int(score["total_gt"] > score["tp"]),
            "score_gain_if_perfect": 1.0 - score["f1"],
            "predictions": "|".join(preds),
            "gold": "|".join(gold),
        }
        row_details.append(detail)
        relation_rows[score["Relation"]].append(detail)

    total_rows = len(row_details)
    relation_report = {}
    for relation, rows in sorted(relation_rows.items()):
        empty_pred_with_gold = [row for row in rows if row["pred_count"] == 0 and row["gold_count"] > 0]
        nonempty_zero = [row for row in rows if row["pred_count"] > 0 and row["gold_count"] > 0 and row["f1"] == 0]
        fp_pressure = [row for row in rows if row["has_false_positive_pressure"]]
        fn_pressure = [row for row in rows if row["has_false_negative_pressure"]]
        gain_mass = sum(row["score_gain_if_perfect"] for row in rows)
        relation_report[relation] = {
            "rows": len(rows),
            "macro_f1": summary[relation]["macro-f1"],
            "macro_p": summary[relation]["macro-p"],
            "macro_r": summary[relation]["macro-r"],
            "micro_f1": summary[relation]["micro-f1"],
            "avg_predictions": summary[relation]["avg. #preds"],
            "empty_predictions": summary[relation]["#empty preds"],
            "empty_pred_with_gold_rows": len(empty_pred_with_gold),
            "nonempty_gold_zero_f1_rows": len(nonempty_zero),
            "rows_with_false_positive_pressure": len(fp_pressure),
            "rows_with_false_negative_pressure": len(fn_pressure),
            "mean_possible_row_f1_gain": gain_mass / len(rows),
            "official_macro_gain_if_relation_perfect": gain_mass / total_rows,
        }

    priority_rows = sorted(
        row_details,
        key=lambda row: (
            -row["score_gain_if_perfect"],
            -row["gold_count"],
            row["pred_count"],
            row["Relation"],
            row["SubjectEntity"],
        ),
    )[: args.top_n]

    no_gold_priority = [
        {
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
            "f1": row["f1"],
            "p": row["p"],
            "r": row["r"],
            "tp": row["tp"],
            "pred_count": row["pred_count"],
            "gold_count": row["gold_count"],
            "pred_empty": row["pred_empty"],
            "has_false_positive_pressure": row["has_false_positive_pressure"],
            "has_false_negative_pressure": row["has_false_negative_pressure"],
            "predictions": row["predictions"],
        }
        for row in priority_rows
    ]

    full_errors_path = args.output_dir / "current_error_rows_with_gold.tsv"
    priority_path = args.output_dir / "prompt_priority_rows_no_gold.tsv"
    write_tsv(
        full_errors_path,
        row_details,
        [
            "SubjectEntity",
            "Relation",
            "f1",
            "p",
            "r",
            "tp",
            "pred_count",
            "gold_count",
            "pred_empty",
            "gold_empty",
            "has_false_positive_pressure",
            "has_false_negative_pressure",
            "score_gain_if_perfect",
            "predictions",
            "gold",
        ],
    )
    write_tsv(
        priority_path,
        no_gold_priority,
        [
            "SubjectEntity",
            "Relation",
            "f1",
            "p",
            "r",
            "tp",
            "pred_count",
            "gold_count",
            "pred_empty",
            "has_false_positive_pressure",
            "has_false_negative_pressure",
            "predictions",
        ],
    )

    relation_priority = sorted(
        relation_report.items(),
        key=lambda item: item[1]["official_macro_gain_if_relation_perfect"],
        reverse=True,
    )
    pressure_counter = Counter()
    for row in row_details:
        if row["pred_count"] == 0 and row["gold_count"] > 0:
            pressure_counter[(row["Relation"], "empty_recall")] += 1
        if row["pred_count"] > row["tp"]:
            pressure_counter[(row["Relation"], "precision")] += 1
        if row["gold_count"] > row["tp"]:
            pressure_counter[(row["Relation"], "recall")] += 1

    report = {
        "baseline": str(args.baseline),
        "gold": str(args.gold),
        "baseline_macro_f1": summary["*** All Relations ***"]["macro-f1"],
        "gap_to_0p70": 0.70 - summary["*** All Relations ***"]["macro-f1"],
        "row_count": total_rows,
        "relation_report": relation_report,
        "relation_priority_by_perfect_headroom": [
            {"relation": relation, **metrics} for relation, metrics in relation_priority
        ],
        "pressure_counts": [
            {"relation": relation, "pressure": pressure, "rows": count}
            for (relation, pressure), count in sorted(pressure_counter.items())
        ],
        "outputs": {
            "full_error_rows_with_gold": str(full_errors_path),
            "prompt_priority_rows_no_gold": str(priority_path),
        },
    }
    report_path = args.output_dir / "current_error_inventory_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "baseline_macro_f1": report["baseline_macro_f1"],
                "gap_to_0p70": report["gap_to_0p70"],
                "top_relation_headroom": report["relation_priority_by_perfect_headroom"][:6],
                "sha256": {
                    "report": sha256(report_path),
                    "full_error_rows_with_gold": sha256(full_errors_path),
                    "prompt_priority_rows_no_gold": sha256(priority_path),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
