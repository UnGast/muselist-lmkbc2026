#!/usr/bin/env python3
"""Merge prediction files by relation.

Example:
  python scripts/merge_predictions.py \
    --default runs/chat/description/predictions.jsonl \
    --relation awardWonBy=runs/chat/award/predictions.jsonl \
    --output runs/merged/description_plus_award.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, format_score_table, read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parents[1]


def parse_relation_override(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected RELATION=PATH")
    relation, path = value.split("=", 1)
    return relation, Path(path)


def index_predictions(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["SubjectEntity"], row["Relation"]): row for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--default", type=Path, required=True)
    parser.add_argument("--relation", type=parse_relation_override, action="append", default=[])
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    input_rows = read_jsonl(args.input)
    default_index = index_predictions(read_jsonl(args.default))
    overrides = {relation: index_predictions(read_jsonl(path)) for relation, path in args.relation}

    merged = []
    for row in input_rows:
        key = (row["SubjectEntity"], row["Relation"])
        source = overrides.get(row["Relation"], default_index)
        merged.append(source.get(key, default_index.get(key, {
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
            "ObjectEntities": [],
        })))

    write_jsonl(args.output, merged)
    if args.gold.exists():
        summary = evaluate_matching_predictions(merged, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
