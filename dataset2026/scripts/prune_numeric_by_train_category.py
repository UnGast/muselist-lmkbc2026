#!/usr/bin/env python3
"""Prune implausible numeric candidates using released-train category ranges."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    format_score_table,
    parse_float,
    read_jsonl,
    write_jsonl,
)


def subject_categories(subject: str, relation: str) -> list[str]:
    lowered = subject.lower()
    categories: list[str] = []
    if relation == "hasArea":
        if re.search(r"\blake\b", lowered):
            categories.append("lake")
        if re.search(r"\bisland\b|\bisle\b|\bîle\b", lowered):
            categories.append("island")
        if re.search(r"\briver\b", lowered):
            categories.append("river")
        if re.search(r"\bmount\b|\bmountain\b|\brange\b", lowered):
            categories.append("mountain")
    elif relation == "hasCapacity":
        if re.search(
            r"\bstadium\b|\bfield\b|\barena\b|\bpark\b|\bground\b|\bbowl\b|\bcenter\b|\bcentre\b|\bcoliseum\b|\bgymnasium\b",
            lowered,
        ):
            categories.append("venue")
    return categories or ["other"]


def build_ranges(train_rows: list[dict[str, Any]], min_examples: int) -> dict[tuple[str, str], tuple[float, float, int]]:
    values_by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in train_rows:
        relation = row["Relation"]
        if relation not in {"hasArea", "hasCapacity"}:
            continue
        for category in subject_categories(row["SubjectEntity"], relation):
            for obj in canonical_objects(row):
                value = parse_float(obj)
                if value is not None and value > 0:
                    values_by_key[(relation, category)].append(value)
    return {
        key: (min(values), max(values), len(values))
        for key, values in values_by_key.items()
        if len(values) >= min_examples
    }


def closest_to_range(objects: list[str], low: float, high: float) -> str:
    def distance(obj: str) -> float:
        value = parse_float(obj)
        if value is None or value <= 0:
            return float("inf")
        if value < low:
            return low / value
        if value > high:
            return value / high
        return 0.0

    return min(objects, key=distance)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--low-factor", type=float, default=2.0)
    parser.add_argument("--high-factor", type=float, default=1.0)
    parser.add_argument("--min-examples", type=int, default=8)
    parser.add_argument("--allow-other-fallback", action="store_true")
    parser.add_argument("--empty-if-all-pruned", action="store_true")
    args = parser.parse_args()

    ranges = build_ranges(read_jsonl(args.train), args.min_examples)
    rows = deepcopy(read_jsonl(args.input))
    changes: list[dict[str, Any]] = []

    for row in rows:
        relation = row["Relation"]
        if relation not in {"hasArea", "hasCapacity"}:
            continue
        categories = subject_categories(row["SubjectEntity"], relation)
        keys = [(relation, category) for category in categories if (relation, category) in ranges]
        if not keys and args.allow_other_fallback and (relation, "other") in ranges:
            keys = [(relation, "other")]
        if not keys:
            continue

        low = min(ranges[key][0] for key in keys) / args.low_factor
        high = max(ranges[key][1] for key in keys) * args.high_factor
        old_objects = canonical_objects(row)
        new_objects = []
        for obj in old_objects:
            value = parse_float(obj)
            if value is None or value <= 0 or low <= value <= high:
                new_objects.append(obj)
        if not new_objects and old_objects and not args.empty_if_all_pruned:
            new_objects = [closest_to_range(old_objects, low, high)]
        if new_objects != old_objects:
            row["ObjectEntities"] = new_objects
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "categories": ",".join(categories),
                    "low": low,
                    "high": high,
                    "old": "|".join(old_objects),
                    "new": "|".join(new_objects),
                }
            )

    write_jsonl(args.output, rows)
    summary = None
    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))

    change_path = args.output.with_suffix(".changes.tsv")
    with change_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["SubjectEntity", "Relation", "categories", "low", "high", "old", "new"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(changes)

    print(f"Wrote {args.output}")
    print(f"Wrote {change_path}")
    print(f"Changed rows: {len(changes)}")
    if summary:
        print(f"Macro-F1: {summary['*** All Relations ***']['macro-f1']:.10f}")


if __name__ == "__main__":
    main()
