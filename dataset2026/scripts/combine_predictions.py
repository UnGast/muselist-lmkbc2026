#!/usr/bin/env python3
"""Combine two prediction files with simple deterministic policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, format_score_table, normalize_string, read_jsonl, write_jsonl


def index_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["SubjectEntity"], row["Relation"]): row for row in rows}


def choose(primary: dict, fallback: dict, mode: str) -> dict:
    primary_objects = primary.get("ObjectEntities", [])
    fallback_objects = fallback.get("ObjectEntities", [])
    if mode == "primary_nonempty_else_fallback":
        objects = primary_objects if primary_objects else fallback_objects
    elif mode == "fallback_nonempty_else_primary":
        objects = fallback_objects if fallback_objects else primary_objects
    elif mode == "union":
        objects = []
        seen = set()
        for value in primary_objects + fallback_objects:
            key = normalize_string(str(value))
            if key in seen:
                continue
            seen.add(key)
            objects.append(value)
    elif mode == "intersection":
        fallback_keys = {normalize_string(str(value)) for value in fallback_objects}
        objects = [value for value in primary_objects if normalize_string(str(value)) in fallback_keys]
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return {
        "SubjectEntity": primary["SubjectEntity"],
        "Relation": primary["Relation"],
        "ObjectEntities": objects,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--fallback", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["primary_nonempty_else_fallback", "fallback_nonempty_else_primary", "union", "intersection"],
        default="primary_nonempty_else_fallback",
    )
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    primary_rows = read_jsonl(args.primary)
    fallback_index = index_rows(read_jsonl(args.fallback))
    combined = []
    for primary in primary_rows:
        key = (primary["SubjectEntity"], primary["Relation"])
        fallback = fallback_index.get(key, {
            "SubjectEntity": primary["SubjectEntity"],
            "Relation": primary["Relation"],
            "ObjectEntities": [],
        })
        combined.append(choose(primary, fallback, args.mode))

    write_jsonl(args.output, combined)
    if args.gold.exists():
        summary = evaluate_matching_predictions(combined, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
