#!/usr/bin/env python3
"""Build per-row candidate lists from label-free prediction artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, dedupe_preserve_order, normalize_string, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def subject_tokens(subject: str) -> set[str]:
    return {token for token in normalize_string(subject).split() if len(token) >= 4}


def keep_candidate(relation: str, subject: str, value: str) -> bool:
    if relation != "personHasCityOfDeath":
        return True
    normalized = normalize_string(value)
    if not normalized:
        return False
    bad_exact = {"answer", "answer1", "answer 1", "city", "death city", "unknown city"}
    if normalized in bad_exact:
        return False
    if "answer" in normalized or "death city" in normalized or " s death" in normalized:
        return False
    if value.strip().endswith("City") and " " not in value.strip():
        return False
    overlap = subject_tokens(subject) & set(normalized.split())
    if overlap:
        return False
    return True


def append_unique(values: list[str], additions: list[str], limit: int, relation: str, subject: str) -> None:
    seen = {normalize_string(value) for value in values}
    for value in dedupe_preserve_order(additions):
        if not keep_candidate(relation, subject, value):
            continue
        key = normalize_string(value)
        if not key or key in seen:
            continue
        values.append(value)
        seen.add(key)
        if limit and len(values) >= limit:
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-candidates", type=int, default=12)
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    relation_rows = [row for row in baseline_rows if row.get("Relation") == args.relation]
    candidates_by_key: dict[tuple[str, str], list[str]] = {}
    for row in relation_rows:
        candidates_by_key[row_key(row)] = []
        append_unique(candidates_by_key[row_key(row)], canonical_objects(row), args.max_candidates, args.relation, row["SubjectEntity"])

    source_stats = []
    source_hits: Counter[tuple[str, str]] = Counter()
    for source in args.source:
        rows = read_jsonl(source)
        used_rows = 0
        added_values = 0
        before_total = sum(len(values) for values in candidates_by_key.values())
        for row in rows:
            if row.get("Relation") != args.relation:
                continue
            key = row_key(row)
            if key not in candidates_by_key:
                continue
            before = len(candidates_by_key[key])
            append_unique(candidates_by_key[key], canonical_objects(row), args.max_candidates, args.relation, row["SubjectEntity"])
            delta = len(candidates_by_key[key]) - before
            if delta:
                used_rows += 1
                added_values += delta
                source_hits[key] += delta
        source_stats.append(
            {
                "source": str(source),
                "sha256": sha256(source),
                "rows": len(rows),
                "used_rows_with_new_values": used_rows,
                "new_values": added_values,
                "total_values_before": before_total,
                "total_values_after": sum(len(values) for values in candidates_by_key.values()),
            }
        )

    out_rows = []
    histogram = Counter()
    rows_with_alternatives = 0
    rows_with_any_candidate = 0
    for row in relation_rows:
        values = candidates_by_key[row_key(row)]
        histogram[len(values)] += 1
        if values:
            rows_with_any_candidate += 1
        if len(values) > len(canonical_objects(row)):
            rows_with_alternatives += 1
        out_rows.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "ObjectEntities": values,
            }
        )

    write_jsonl(args.output, out_rows)
    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "relation": args.relation,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "max_candidates": args.max_candidates,
        "rows": len(out_rows),
        "rows_with_any_candidate": rows_with_any_candidate,
        "rows_with_alternatives": rows_with_alternatives,
        "candidate_count_histogram": {str(k): v for k, v in sorted(histogram.items())},
        "source_stats": source_stats,
        "keys_receiving_new_values": len(source_hits),
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "output_sha256": report["output_sha256"],
                "report": str(report_path),
                "report_sha256": sha256(report_path),
                "rows_with_alternatives": rows_with_alternatives,
                "candidate_count_histogram": report["candidate_count_histogram"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
