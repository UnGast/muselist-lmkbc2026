#!/usr/bin/env python3
"""Filter numeric predictions by proximity to a reference prediction file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, format_score_table, parse_float, read_jsonl, write_jsonl


def index_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["SubjectEntity"], row["Relation"]): row for row in rows}


def near_reference(value: str, reference_values: list[float], tolerance: float) -> bool:
    parsed = parse_float(value)
    if parsed is None:
        return False
    return any(abs(parsed - ref) <= tolerance * max(abs(ref), 1.0) for ref in reference_values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.75)
    parser.add_argument("--fallback", choices=["base", "empty"], default="base")
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    args = parser.parse_args()

    reference = index_rows(read_jsonl(args.reference))
    rows = []
    changed = 0
    for row in read_jsonl(args.base):
        ref_row = reference.get((row["SubjectEntity"], row["Relation"]), {"ObjectEntities": []})
        ref_values = [
            parsed
            for value in ref_row.get("ObjectEntities", [])
            if (parsed := parse_float(value)) is not None
        ]
        kept = []
        if ref_values:
            kept = [
                value
                for value in row.get("ObjectEntities", [])
                if near_reference(str(value), ref_values, args.tolerance)
            ]
        if not kept and args.fallback == "base":
            kept = row.get("ObjectEntities", [])
        if kept != row.get("ObjectEntities", []):
            changed += 1
        rows.append({
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
            "ObjectEntities": kept,
        })

    write_jsonl(args.output, rows)
    if args.gold.exists():
        summary = evaluate_matching_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output} changed={changed}")


if __name__ == "__main__":
    main()
