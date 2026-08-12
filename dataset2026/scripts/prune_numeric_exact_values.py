#!/usr/bin/env python3
"""Drop exact numeric values from selected numeric relations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, format_score_table, parse_float, prediction_row, read_jsonl, write_jsonl


def normalize_number(value: str) -> str | None:
    parsed = parse_float(value)
    if parsed is None:
        return None
    if abs(parsed - round(parsed)) < 1e-9:
        return str(int(round(parsed)))
    return ("%f" % parsed).rstrip("0").rstrip(".")


def parse_drop(value: str) -> tuple[str, set[str]]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected RELATION=VALUE,VALUE,...")
    relation, raw_values = value.split("=", 1)
    normalized = {normalize_number(item.strip()) for item in raw_values.split(",") if item.strip()}
    return relation, {item for item in normalized if item is not None}


def prune_rows(rows: list[dict], drops: dict[str, set[str]]) -> list[dict]:
    pruned = []
    for row in rows:
        relation = row["Relation"]
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        if relation in drops:
            objects = [value for value in objects if normalize_number(value) not in drops[relation]]
        pruned.append(prediction_row(row, objects))
    return pruned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--drop", type=parse_drop, action="append", required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    drops = dict(args.drop)
    rows = read_jsonl(args.predictions)
    pruned = prune_rows(rows, drops)
    write_jsonl(args.output, pruned)

    if args.gold.exists():
        before = evaluate_matching_predictions(rows, read_jsonl(args.gold))
        after = evaluate_matching_predictions(pruned, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(after, indent=2, ensure_ascii=False) + "\n")
        print("Before")
        print(format_score_table(before))
        print()
        print("After")
        print(format_score_table(after))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
