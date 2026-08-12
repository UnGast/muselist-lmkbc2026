#!/usr/bin/env python3
"""Diagnose repeated award-recipient pruning on institutional award rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260625_latest_area_scale_variant_sweep"
    / "area_scale_0p1_min1_max100_append_cap3.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_award_institutional_repeated_prune"
PATTERNS = [
    re.compile(pattern, re.I)
    for pattern in [
        r"honorary doctor",
        r"honorary membership",
        r"\bfellow\b",
        r"\bfellows\b",
        r"order of",
        r"medal of",
        r"peace prize",
    ]
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_institutional_subject(subject: str) -> bool:
    return any(pattern.search(subject) for pattern in PATTERNS)


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def collect_counts(rows: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, str]]:
    counts: dict[str, int] = {}
    display: dict[str, str] = {}
    for row in rows:
        if row.get("Relation") != "awardWonBy" or not is_institutional_subject(row["SubjectEntity"]):
            continue
        seen = set()
        for obj in canonical_objects(row):
            norm = normalize_string(obj)
            if not norm or norm in seen:
                continue
            counts[norm] = counts.get(norm, 0) + 1
            display.setdefault(norm, obj)
            seen.add(norm)
    return counts, display


def train_award_norms(train_rows: list[dict[str, Any]]) -> set[str]:
    return {
        normalize_string(obj)
        for row in train_rows
        if row.get("Relation") == "awardWonBy"
        for obj in canonical_objects(row)
        if normalize_string(obj)
    }


def build_candidate(
    rows: list[dict[str, Any]],
    counts: dict[str, int],
    train_norms: set[str],
    *,
    min_count: int,
    keep_train_vocab: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidate = deepcopy(rows)
    changes = []
    for row in candidate:
        if row.get("Relation") != "awardWonBy" or not is_institutional_subject(row["SubjectEntity"]):
            continue
        old = canonical_objects(row)
        new = []
        dropped = []
        for obj in old:
            norm = normalize_string(obj)
            should_drop = counts.get(norm, 0) >= min_count and (
                not keep_train_vocab or norm not in train_norms
            )
            if should_drop:
                dropped.append(obj)
            else:
                new.append(obj)
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "min_count": min_count,
                    "keep_train_vocab": keep_train_vocab,
                    "old_count": len(old),
                    "new_count": len(new),
                    "dropped_count": len(dropped),
                    "dropped": "|".join(dropped),
                    "old": "|".join(old),
                    "new": "|".join(new),
                }
            )
    return candidate, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-counts", default="2,3,4,5")
    args = parser.parse_args()

    rows = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    train_rows = read_jsonl(args.train)
    counts, display = collect_counts(rows)
    train_norms = train_award_norms(train_rows)
    min_counts = [int(item) for item in args.min_counts.split(",") if item.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    repeated = [
        {
            "object": display[norm],
            "normalized": norm,
            "institutional_row_count": count,
            "in_train_award_vocab": norm in train_norms,
        }
        for norm, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= 2
    ]
    write_tsv(
        args.output_dir / "repeated_institutional_award_objects.tsv",
        repeated,
        ["object", "normalized", "institutional_row_count", "in_train_award_vocab"],
    )

    baseline_summary = evaluate_predictions(rows, gold)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "gold": str(args.gold),
        "train": str(args.train),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_award_f1": baseline_summary["awardWonBy"]["macro-f1"],
        "baseline_award_p": baseline_summary["awardWonBy"]["macro-p"],
        "baseline_award_r": baseline_summary["awardWonBy"]["macro-r"],
        "institutional_subject_patterns": [pattern.pattern for pattern in PATTERNS],
        "repeated_objects_tsv": str(args.output_dir / "repeated_institutional_award_objects.tsv"),
        "runs": [],
    }

    for min_count in min_counts:
        for keep_train_vocab in [True, False]:
            name = f"drop_institutional_repeated_minc{min_count}_{'keeptrain' if keep_train_vocab else 'all'}"
            candidate, changes = build_candidate(
                rows,
                counts,
                train_norms,
                min_count=min_count,
                keep_train_vocab=keep_train_vocab,
            )
            output = args.output_dir / f"{name}.jsonl"
            write_jsonl(output, candidate)
            summary = evaluate_predictions(candidate, gold)
            summary_path = output.with_suffix(".summary.json")
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            changes_path = output.with_suffix(".changes.tsv")
            write_tsv(
                changes_path,
                changes,
                [
                    "SubjectEntity",
                    "min_count",
                    "keep_train_vocab",
                    "old_count",
                    "new_count",
                    "dropped_count",
                    "dropped",
                    "old",
                    "new",
                ],
            )
            report["runs"].append(
                {
                    "name": name,
                    "min_count": min_count,
                    "keep_train_vocab": keep_train_vocab,
                    "output": str(output),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "changed_rows": len(changes),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "award_f1": summary["awardWonBy"]["macro-f1"],
                    "award_p": summary["awardWonBy"]["macro-p"],
                    "award_r": summary["awardWonBy"]["macro-r"],
                    "sha256": sha256(output),
                }
            )

    report["runs"].sort(key=lambda row: (row["macro_f1"], row["award_f1"]), reverse=True)
    report_path = args.output_dir / "award_institutional_repeated_prune_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "top": report["runs"][:8]}, indent=2))
    print(f"Report SHA-256: {sha256(report_path)}")


if __name__ == "__main__":
    main()
