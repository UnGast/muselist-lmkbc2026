#!/usr/bin/env python3
"""Convert candidate-choice response JSONL into component predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, normalize_string, parse_object_list, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def choice_values(row: dict[str, Any]) -> list[str]:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(row.get("raw", ""))
    return [str(value) for value in parsed]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()

    baseline_rows = [row for row in read_jsonl(args.baseline) if row.get("Relation") == args.relation]
    candidates_by_key: dict[tuple[str, str], list[str]] = {
        row_key(row): canonical_objects(row) for row in baseline_rows
    }
    candidate_lookup = {
        key: {normalize_string(value): value for value in values}
        for key, values in candidates_by_key.items()
    }

    counts_by_key: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    sample_counts: Counter[tuple[str, str]] = Counter()
    ignored = 0
    for row in read_jsonl(args.responses):
        if row.get("Relation") != args.relation:
            continue
        key = row_key(row)
        sample_counts[key] += 1
        lookup = candidate_lookup.get(key, {})
        seen_in_sample = set()
        for value in choice_values(row):
            matched = lookup.get(normalize_string(value))
            if matched is None or matched in seen_in_sample:
                ignored += 1
                continue
            counts_by_key[key][matched] += 1
            seen_in_sample.add(matched)

    out_rows = []
    for row in baseline_rows:
        key = row_key(row)
        samples = sample_counts.get(key, 0)
        chosen = []
        for candidate in candidates_by_key[key]:
            count = counts_by_key[key][candidate]
            frac = count / samples if samples else 0.0
            if count >= args.min_count and frac >= args.threshold:
                chosen.append(candidate)
        out_rows.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "ObjectEntities": chosen,
            }
        )

    write_jsonl(args.output, out_rows)
    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "relation": args.relation,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "rows": len(out_rows),
        "response_rows": sum(sample_counts.values()),
        "covered_rows": len(sample_counts),
        "ignored_unmatched_values": ignored,
        "min_count": args.min_count,
        "threshold": args.threshold,
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "output_sha256": report["output_sha256"], "report": str(report_path), "report_sha256": sha256(report_path)}, indent=2))


if __name__ == "__main__":
    main()
