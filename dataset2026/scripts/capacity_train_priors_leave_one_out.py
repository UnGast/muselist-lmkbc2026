#!/usr/bin/env python3
"""Leave-one-out diagnostic for capacity venue-type/location medians."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from capacity_train_priors import format_capacity, group_keys, object_value
from lmkbc_utils import evaluate_matching_predictions, prediction_row, read_jsonl


def build_medians_excluding(
    train_rows: list[dict[str, Any]],
    excluded_subject: str,
    min_group_size: int,
) -> dict[tuple[str, str], float]:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in train_rows:
        if row["Relation"] != "hasCapacity" or row["SubjectEntity"] == excluded_subject:
            continue
        value = object_value(row)
        if value is None:
            continue
        for key in group_keys(row["SubjectEntity"]):
            groups[key].append(value)
    return {key: statistics.median(values) for key, values in groups.items() if len(values) >= min_group_size}


def predict_from_medians(row: dict[str, Any], medians: dict[tuple[str, str], float], max_preds: int) -> list[str]:
    objects = []
    seen = set()
    for key in group_keys(row["SubjectEntity"]):
        if key not in medians:
            continue
        value = format_capacity(medians[key])
        if value not in seen:
            seen.add(value)
            objects.append(value)
        if len(objects) >= max_preds:
            break
    return objects


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-group-sizes", type=int, nargs="+", default=[2, 3, 4, 5, 8, 10, 15, 20])
    parser.add_argument("--max-preds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    rows = [
        row for row in read_jsonl(args.train)
        if row["Relation"] == "hasCapacity" and object_value(row) is not None
    ]
    report = []
    for min_group_size in args.min_group_sizes:
        for max_preds in args.max_preds:
            predictions = []
            covered = 0
            for row in rows:
                medians = build_medians_excluding(rows, row["SubjectEntity"], min_group_size)
                objects = predict_from_medians(row, medians, max_preds)
                if objects:
                    covered += 1
                predictions.append(prediction_row(row, objects))
            summary = evaluate_matching_predictions(predictions, rows)["hasCapacity"]
            report.append(
                {
                    "min_group_size": min_group_size,
                    "max_preds": max_preds,
                    "covered": covered,
                    "macro_f1": summary["macro-f1"],
                    "macro_p": summary["macro-p"],
                    "macro_r": summary["macro-r"],
                    "avg_preds": summary["avg. #preds"],
                    "empty": summary["#empty preds"],
                }
            )
    report.sort(key=lambda item: (item["macro_f1"], item["macro_p"]), reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("min_group max_preds covered macro_f1 macro_p macro_r")
    for item in report:
        print(
            f"{item['min_group_size']:9d} {item['max_preds']:9d} {item['covered']:7d} "
            f"{item['macro_f1']:.6f} {item['macro_p']:.6f} {item['macro_r']:.6f}"
        )
    print(f"Wrote {args.output}")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
