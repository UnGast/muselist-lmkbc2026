#!/usr/bin/env python3
"""Sweep aggregation thresholds over a saved raw generation file."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import aggregate_samples, evaluate_matching_predictions, format_score_table, prediction_row, read_jsonl


ROOT = Path(__file__).resolve().parents[1]


def predictions_for_threshold(raw_rows: list[dict], threshold: float) -> list[dict]:
    grouped = defaultdict(list)
    meta = {}
    for row in raw_rows:
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[key].append(row.get("parsed", []))
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}
    return [
        prediction_row(meta[key], aggregate_samples(meta[key]["Relation"], grouped[key], threshold))
        for key in sorted(grouped)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_jsonl", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--thresholds", default="0.10,0.20,0.30,0.35,0.40,0.50,0.60,0.70")
    args = parser.parse_args()

    raw_rows = read_jsonl(args.raw_jsonl)
    gold_rows = read_jsonl(args.gold)
    thresholds = [float(item) for item in args.thresholds.split(",")]
    best = None
    print("threshold  macro_f1  macro_p  macro_r  micro_f1")
    for threshold in thresholds:
        summary = evaluate_matching_predictions(predictions_for_threshold(raw_rows, threshold), gold_rows)
        all_rel = summary["*** All Relations ***"]
        print(
            f"{threshold:<9.2f}  {all_rel['macro-f1']:<8.4f}  "
            f"{all_rel['macro-p']:<7.4f}  {all_rel['macro-r']:<7.4f}  {all_rel['micro-f1']:<8.4f}"
        )
        if best is None or all_rel["macro-f1"] > best[0]:
            best = (all_rel["macro-f1"], threshold, summary)
    if best is not None:
        print(f"\nBest threshold: {best[1]:.2f}")
        print(format_score_table(best[2]))


if __name__ == "__main__":
    main()
