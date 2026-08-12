#!/usr/bin/env python3
"""Add conservative cleaned variants for noisy award recipient strings."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, format_score_table, prediction_row, read_jsonl, write_jsonl


def variants_for(value: str) -> list[str]:
    variants: list[str] = []
    stripped = value.strip()
    bullet = re.sub(r"^[-*•]\s*", "", stripped).strip()
    if bullet != stripped and bullet:
        variants.append(bullet)
    no_paren = re.sub(r"\s*\([^)]{1,80}\)\s*$", "", bullet).strip()
    if no_paren and no_paren != stripped and no_paren != bullet:
        variants.append(no_paren)
    if " - " in bullet:
        head = bullet.split(" - ", 1)[0].strip()
        if head and head != bullet:
            variants.append(head)
    return [v for v in variants if 2 < len(v) <= 80]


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
            extra = []
            for value in objects:
                extra.extend(variants_for(value))
            objects = objects + extra
        rows.append(prediction_row(row, objects))

    write_jsonl(args.output, rows)
    if args.gold.exists():
        summary = evaluate_matching_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
