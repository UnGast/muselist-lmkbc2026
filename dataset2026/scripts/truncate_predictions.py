#!/usr/bin/env python3
"""Truncate prediction object lists with relation-specific limits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, format_score_table, prediction_row, read_jsonl, write_jsonl


def parse_limit(value: str) -> tuple[str, int]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected RELATION=COUNT")
    relation, raw_count = value.split("=", 1)
    try:
        count = int(raw_count)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("COUNT must be an integer") from exc
    if count < 0:
        raise argparse.ArgumentTypeError("COUNT must be non-negative")
    return relation, count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--limit", type=parse_limit, action="append", default=[])
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    limits = dict(args.limit)
    rows = []
    for row in read_jsonl(args.predictions):
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        if row["Relation"] in limits:
            objects = objects[:limits[row["Relation"]]]
        rows.append(prediction_row(row, objects))

    write_jsonl(args.output, rows)
    if args.gold.exists():
        summary = evaluate_matching_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
