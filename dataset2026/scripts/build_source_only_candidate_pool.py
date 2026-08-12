#!/usr/bin/env python3
"""Build candidate lists from source component files without baseline values."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, dedupe_preserve_order, normalize_string, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def append_unique(values: list[str], additions: list[str], max_candidates: int) -> int:
    seen = {normalize_string(value) for value in values}
    added = 0
    for value in dedupe_preserve_order(additions):
        key = normalize_string(value)
        if not key or key in seen:
            continue
        values.append(value)
        seen.add(key)
        added += 1
        if max_candidates and len(values) >= max_candidates:
            break
    return added


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", type=Path, required=True, help="Rows defining subject/relation keys.")
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-candidates", type=int, default=12)
    args = parser.parse_args()

    template_rows = [row for row in read_jsonl(args.template) if row.get("Relation") == args.relation]
    candidates_by_key: dict[tuple[str, str], list[str]] = {row_key(row): [] for row in template_rows}
    subject_by_key = {row_key(row): row["SubjectEntity"] for row in template_rows}

    source_stats: list[dict[str, Any]] = []
    for source in args.source:
        rows = read_jsonl(source)
        used_rows = 0
        added_values = 0
        for row in rows:
            if row.get("Relation") != args.relation:
                continue
            key = row_key(row)
            if key not in candidates_by_key:
                continue
            before = len(candidates_by_key[key])
            added = append_unique(candidates_by_key[key], canonical_objects(row), args.max_candidates)
            if added:
                used_rows += 1
                added_values += added
            if args.max_candidates and len(candidates_by_key[key]) >= args.max_candidates and before >= args.max_candidates:
                continue
        source_stats.append(
            {
                "source": str(source),
                "sha256": sha256(source),
                "rows": len(rows),
                "used_rows_with_new_values": used_rows,
                "new_values": added_values,
            }
        )

    out_rows = []
    histogram: Counter[int] = Counter()
    rows_with_candidates = 0
    for key, values in candidates_by_key.items():
        histogram[len(values)] += 1
        if values:
            rows_with_candidates += 1
        out_rows.append({"SubjectEntity": subject_by_key[key], "Relation": key[1], "ObjectEntities": values})

    write_jsonl(args.output, out_rows)
    report = {
        "goal": "build source-only candidate lists without baseline/gold values",
        "template": str(args.template),
        "template_sha256": sha256(args.template),
        "relation": args.relation,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "max_candidates": args.max_candidates,
        "rows": len(out_rows),
        "rows_with_candidates": rows_with_candidates,
        "candidate_count_histogram": {str(k): v for k, v in sorted(histogram.items())},
        "source_stats": source_stats,
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": report["output_sha256"], "report": str(report_path), "report_sha256": sha256(report_path)}, indent=2))


if __name__ == "__main__":
    main()
