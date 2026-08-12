#!/usr/bin/env python3
"""Select source rows where a prediction file currently abstains."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, canonical_objects, read_jsonl, write_jsonl


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--relations", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    allowed = {item.strip() for item in args.relations.split(",") if item.strip()}
    source_rows = read_jsonl(args.source)
    prediction_by_key = {key(row): row for row in read_jsonl(args.predictions)}

    selected = []
    report = []
    for row in source_rows:
        if row["Relation"] not in allowed:
            continue
        pred = prediction_by_key.get(key(row))
        if pred is None:
            continue
        pred_objects = canonical_objects(pred)
        if pred_objects:
            continue
        selected.append(row)
        report.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "source_object_count": len(canonical_objects(row)),
            }
        )
        if args.limit and len(selected) >= args.limit:
            break

    write_jsonl(args.output, selected)
    report_path = args.report or args.output.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(selected)} rows to {args.output}")
    print(f"Wrote {report_path}")
    print(f"Output SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")
    print(f"Report SHA-256: {hashlib.sha256(report_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
