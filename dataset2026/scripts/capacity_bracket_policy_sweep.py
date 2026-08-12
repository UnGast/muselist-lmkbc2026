#!/usr/bin/env python3
"""Apply capacity bracket votes as a deterministic pruning signal.

The bracket responses are closed-book model outputs such as
``low_1000_4999`` or ``major_20000_39999``. This script never adds or replaces
capacity values. It only removes an existing numeric prediction if another
existing value for the same row falls in a bracket supported by the votes, and
falls back to the original row when pruning would empty the row.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from capacity_bracket_calibration_report import (
    KNOWN,
    allowed_brackets,
    bracket_for_number,
    parsed_brackets,
)
from lmkbc_utils import evaluate_matching_predictions, parse_float, read_jsonl, write_jsonl


RELATION = "hasCapacity"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def vote_counts(responses: Path) -> dict[tuple[str, str], Counter[str]]:
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in read_jsonl(responses):
        if row.get("Relation") != RELATION:
            continue
        for bracket in parsed_brackets(row):
            counts[key(row)][bracket] += 1
    return counts


def numeric_bracket(value: Any) -> str | None:
    parsed = parse_float(value[0] if isinstance(value, list) and value else value)
    if parsed is None:
        return None
    return bracket_for_number(parsed)


def canonical(value: Any) -> str:
    return str(value[0] if isinstance(value, list) and value else value)


def apply_policy(
    rows0: list[dict[str, Any]],
    counts_by_key: dict[tuple[str, str], Counter[str]],
    *,
    mode: str,
    min_votes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(rows0)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("Relation") != RELATION:
            continue
        objects = list(row.get("ObjectEntities", []))
        if len(objects) <= 1:
            continue
        allowed = allowed_brackets(counts_by_key.get(key(row), Counter()), mode, min_votes)
        if not allowed:
            continue
        kept = []
        dropped = []
        for obj in objects:
            bracket = numeric_bracket(obj)
            if bracket in KNOWN and bracket not in allowed:
                dropped.append(canonical(obj))
            else:
                kept.append(obj)
        if not kept or kept == objects:
            continue
        row["ObjectEntities"] = kept
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "allowed_brackets": sorted(allowed),
                "votes": dict(counts_by_key.get(key(row), Counter())),
                "old": [canonical(obj) for obj in objects],
                "new": [canonical(obj) for obj in kept],
                "dropped": dropped,
            }
        )
    return rows, changes


def write_changes_tsv(path: Path, changes: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["SubjectEntity", "allowed_brackets", "votes", "old", "new", "dropped"],
            delimiter="\t",
        )
        writer.writeheader()
        for change in changes:
            writer.writerow(
                {
                    "SubjectEntity": change["SubjectEntity"],
                    "allowed_brackets": "|".join(change["allowed_brackets"]),
                    "votes": json.dumps(change["votes"], ensure_ascii=False, sort_keys=True),
                    "old": "|".join(change["old"]),
                    "new": "|".join(change["new"]),
                    "dropped": "|".join(change["dropped"]),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold = read_jsonl(args.gold)
    counts = vote_counts(args.responses)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_summary = evaluate_matching_predictions(rows, gold)
    baseline_macro = baseline_summary["*** All Relations ***"]["macro-f1"]
    reports = []
    for mode in ("voted", "top"):
        for min_votes in (1, 2, 3):
            candidate, changes = apply_policy(rows, counts, mode=mode, min_votes=min_votes)
            summary = evaluate_matching_predictions(candidate, gold)
            stem = f"capacity_bracket_prune_to_{mode}_brackets_min{min_votes}"
            pred_path = args.output_dir / f"{stem}.jsonl"
            summary_path = args.output_dir / f"{stem}.summary.json"
            changes_path = args.output_dir / f"{stem}.changes.tsv"
            write_jsonl(pred_path, candidate)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            write_changes_tsv(changes_path, changes)
            reports.append(
                {
                    "name": stem,
                    "mode": mode,
                    "min_votes": min_votes,
                    "output": str(pred_path),
                    "output_sha256": sha256(pred_path),
                    "summary": str(summary_path),
                    "summary_sha256": sha256(summary_path),
                    "changes": str(changes_path),
                    "changes_sha256": sha256(changes_path),
                    "changed_rows": len(changes),
                    "dropped_values": sum(len(change["dropped"]) for change in changes),
                    "baseline_macro_f1": baseline_macro,
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "capacity_f1": summary[RELATION]["macro-f1"],
                    "capacity_p": summary[RELATION]["macro-p"],
                    "capacity_r": summary[RELATION]["macro-r"],
                    "sample_changes": changes[:10],
                }
            )

    reports.sort(key=lambda row: (row["macro_f1"], row["capacity_f1"]), reverse=True)
    report = {
        "predictions": str(args.predictions),
        "predictions_sha256": sha256(args.predictions),
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "baseline_summary": baseline_summary,
        "reports": reports,
    }
    report_path = args.output_dir / "capacity_bracket_policy_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "sha256": sha256(report_path),
                "baseline_macro_f1": baseline_macro,
                "best": reports[:6],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
