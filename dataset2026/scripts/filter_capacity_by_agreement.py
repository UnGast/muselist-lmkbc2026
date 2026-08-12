#!/usr/bin/env python3
"""Filter current capacity predictions by agreement with saved capacity prompts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


def parse_label_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=PATH")
    label, path = value.split("=", 1)
    return label, Path(path)


def numeric_values(raw: object) -> list[float]:
    values: list[float] = []
    for item in parse_object_list(raw):
        value = parse_float(item)
        if value is not None:
            values.append(value)
    if not values:
        for item in parse_numeric_candidates(raw):
            value = parse_float(item)
            if value is not None:
                values.append(value)
    return [value for value in values if 1 <= value <= 500000]


def near(left: float, right: float, tolerance: float) -> bool:
    if right == 0:
        return False
    return abs(left - right) / abs(right) <= tolerance or abs(left - right) / max(abs(left), 1) <= tolerance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--source", type=parse_label_path, action="append", required=True)
    parser.add_argument("--tolerance", type=float, default=0.75)
    parser.add_argument("--min-sources", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=["filter_keep_empty", "filter_fallback_original"],
        default="filter_fallback_original",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_values: dict[str, dict[str, list[float]]] = {}
    for label, path in args.source:
        by_subject: dict[str, list[float]] = defaultdict(list)
        for row in read_jsonl(path):
            if row.get("Relation") != "hasCapacity":
                continue
            by_subject[row["SubjectEntity"]].extend(numeric_values(row.get("raw", "")))
        source_values[label] = by_subject

    rows = deepcopy(read_jsonl(args.input))
    changed = []
    for row in rows:
        if row["Relation"] != "hasCapacity":
            continue
        old = canonical_objects(row)
        kept = []
        for item in old:
            value = parse_float(item)
            if value is None:
                continue
            support_count = 0
            for label, values_by_subject in source_values.items():
                values = values_by_subject.get(row["SubjectEntity"], [])
                if any(near(value, other, args.tolerance) for other in values):
                    support_count += 1
            if support_count >= args.min_sources:
                kept.append(item)
        if args.mode == "filter_fallback_original" and not kept:
            kept = old
        if kept != old:
            changed.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": old,
                    "new": kept,
                }
            )
        row["ObjectEntities"] = kept

    write_jsonl(args.output, rows)
    args.output.with_suffix(".changes.json").write_text(json.dumps(changed, indent=2, ensure_ascii=False) + "\n")
    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(summary["*** All Relations ***"], indent=2))
        print(json.dumps(summary["hasCapacity"], indent=2))
    print(f"Wrote {args.output}")
    print(f"Changed {len(changed)} hasCapacity rows")


if __name__ == "__main__":
    main()
