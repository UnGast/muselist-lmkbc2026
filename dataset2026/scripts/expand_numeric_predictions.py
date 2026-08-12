#!/usr/bin/env python3
"""Add deterministic scaled numeric variants to numeric predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import NUMERIC_RELATIONS, evaluate_matching_predictions, format_score_table, parse_float, prediction_row, read_jsonl, write_jsonl


def format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.6g}"


def within_value_bounds(value: float, min_value: float | None, max_value: float | None) -> bool:
    if min_value is not None and value < min_value:
        return False
    if max_value is not None and value > max_value:
        return False
    return True


def expanded_objects(
    objects: list[str],
    factors: list[float],
    max_objects: int,
    min_value: float | None,
    max_value: float | None,
) -> list[str]:
    out = [str(value) for value in objects]
    seen = {value.strip() for value in out}
    for value in objects:
        number = parse_float(value)
        if number is None:
            continue
        if not within_value_bounds(number, min_value, max_value):
            continue
        for factor in factors:
            candidate = format_number(number * factor)
            if candidate not in seen:
                out.append(candidate)
                seen.add(candidate)
                if max_objects and len(out) >= max_objects:
                    return out
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--relations", default="hasArea,hasCapacity")
    parser.add_argument("--factors", default="0.9,1.1")
    parser.add_argument("--max-objects", type=int, default=0)
    parser.add_argument("--min-value", type=float)
    parser.add_argument("--max-value", type=float)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    relations = {item.strip() for item in args.relations.split(",") if item.strip()}
    factors = [float(item) for item in args.factors.split(",") if item.strip()]
    rows = []
    for row in read_jsonl(args.predictions):
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        if row["Relation"] in NUMERIC_RELATIONS and row["Relation"] in relations:
            objects = expanded_objects(objects, factors, args.max_objects, args.min_value, args.max_value)
        rows.append(prediction_row(row, objects))

    write_jsonl(args.output, rows)
    if args.gold.exists():
        summary = evaluate_matching_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
