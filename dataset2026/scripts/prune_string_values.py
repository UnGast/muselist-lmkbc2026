#!/usr/bin/env python3
"""Drop exact normalized string values from selected relations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import (
    evaluate_matching_predictions,
    format_score_table,
    normalize_string,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def parse_drop(value: str) -> tuple[str, set[str]]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected RELATION=VALUE|||VALUE|||...")
    relation, raw_values = value.split("=", 1)
    values = {
        normalize_string(item.strip())
        for item in raw_values.split("|||")
        if item.strip()
    }
    return relation, values


def prune_rows(rows: list[dict], drops: dict[str, set[str]]) -> list[dict]:
    out = []
    for row in rows:
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        values = drops.get(row["Relation"], set())
        if values:
            objects = [value for value in objects if normalize_string(value) not in values]
        out.append(prediction_row(row, objects))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--drop", type=parse_drop, action="append", required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    pruned = prune_rows(rows, dict(args.drop))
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
