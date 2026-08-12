#!/usr/bin/env python3
"""Build a relation candidate pool from saved full-row prediction artifacts.

The pool is label-free: values are ranked by frequency across saved prediction
JSONLs, with current baseline values kept first. Oracle/diagnostic artifacts are
excluded by path markers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_MARKERS = [
    ".pack.",
    ".responses.",
    ".source_rows.",
    "/raw.jsonl",
    "row_oracle",
    "oracle_non_candidate",
    "valmax",
    "validation_selected",
    "numeric_crossfit_selection_clean",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def excluded(path: Path) -> bool:
    text = path.as_posix()
    return any(marker in text for marker in EXCLUDE_MARKERS)


def same_shape(rows: list[dict[str, Any]], baseline_keys: list[tuple[str, str]]) -> bool:
    if len(rows) != len(baseline_keys):
        return False
    return [row_key(row) for row in rows] == baseline_keys


def append_value(values: list[str], seen: set[str], value: str, max_candidates: int) -> bool:
    key = normalize_string(value)
    if not key or key in seen:
        return False
    values.append(value)
    seen.add(key)
    return len(values) >= max_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "api_smoke")
    parser.add_argument("--relation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--min-source-count", type=int, default=2)
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    baseline_keys = [row_key(row) for row in baseline_rows]
    relation_keys = [row_key(row) for row in baseline_rows if row.get("Relation") == args.relation]
    display: dict[tuple[tuple[str, str], str], str] = {}
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    scanned = 0
    accepted = 0
    skipped: list[dict[str, Any]] = []

    for path in sorted(args.runs_dir.rglob("*.jsonl")):
        rel_path = path.relative_to(ROOT)
        if excluded(rel_path):
            skipped.append({"path": str(rel_path), "reason": "excluded marker"})
            continue
        try:
            rows = read_jsonl(path)
        except Exception as exc:
            skipped.append({"path": str(rel_path), "reason": f"read error: {type(exc).__name__}"})
            continue
        scanned += 1
        if not same_shape(rows, baseline_keys):
            skipped.append({"path": str(rel_path), "reason": f"shape mismatch rows={len(rows)}"})
            continue
        accepted += 1
        for row in rows:
            if row.get("Relation") != args.relation:
                continue
            key = row_key(row)
            for value in canonical_objects(row):
                norm = normalize_string(value)
                if not norm:
                    continue
                counts[key][norm] += 1
                display.setdefault((key, norm), value)

    baseline_by_key = {row_key(row): row for row in baseline_rows}
    out_rows: list[dict[str, Any]] = []
    histogram: Counter[int] = Counter()
    rows_with_alternatives = 0
    for key in relation_keys:
        row = baseline_by_key[key]
        values: list[str] = []
        seen: set[str] = set()
        for value in canonical_objects(row):
            append_value(values, seen, value, args.max_candidates)
        ranked = sorted(
            counts[key].items(),
            key=lambda item: (-item[1], display[(key, item[0])]),
        )
        for norm, count in ranked:
            if count < args.min_source_count:
                continue
            if append_value(values, seen, display[(key, norm)], args.max_candidates):
                break
        if len(values) > len(canonical_objects(row)):
            rows_with_alternatives += 1
        histogram[len(values)] += 1
        out_rows.append({"SubjectEntity": key[0], "Relation": key[1], "ObjectEntities": values})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, out_rows)
    report = {
        "goal": "build label-free frequency-ranked relation candidate pool",
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "runs_dir": str(args.runs_dir),
        "relation": args.relation,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "max_candidates": args.max_candidates,
        "min_source_count": args.min_source_count,
        "scanned_jsonl": scanned,
        "accepted_fullrow_sources": accepted,
        "skipped_count": len(skipped),
        "skipped_sample": skipped[:50],
        "rows": len(out_rows),
        "rows_with_alternatives": rows_with_alternatives,
        "candidate_count_histogram": {str(k): v for k, v in sorted(histogram.items())},
        "exclude_markers": EXCLUDE_MARKERS,
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": report["output_sha256"], "report": str(report_path), "report_sha256": sha256(report_path), "rows_with_alternatives": rows_with_alternatives}, indent=2))


if __name__ == "__main__":
    main()
