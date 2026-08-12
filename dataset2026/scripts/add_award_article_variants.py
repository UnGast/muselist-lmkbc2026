#!/usr/bin/env python3
"""Add simple leading-article variants for award recipient strings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, format_score_table, prediction_row, read_jsonl, write_jsonl


def article_variants(objects: list[str]) -> list[str]:
    variants = []
    for value in objects:
        if value.startswith("The ") and len(value) > 8:
            variants.append(value[4:])
    return variants


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    args = parser.parse_args()

    rows = []
    for row in read_jsonl(args.predictions):
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        if row["Relation"] == "awardWonBy":
            objects = objects + article_variants(objects)
        rows.append(prediction_row(row, objects))

    write_jsonl(args.output, rows)
    if args.gold.exists():
        summary = evaluate_matching_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
