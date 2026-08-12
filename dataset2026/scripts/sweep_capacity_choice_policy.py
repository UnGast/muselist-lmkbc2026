#!/usr/bin/env python3
"""Evaluate capacity candidate-choice responses against a baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, parse_object_list, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_key(value: Any) -> str | None:
    parsed = parse_float(value)
    if parsed is None or parsed <= 0:
        return None
    if abs(parsed - round(parsed)) < 1e-9:
        return str(int(round(parsed)))
    return f"{parsed:.8g}"


def parse_response_choices(row: dict[str, Any]) -> list[str]:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(raw_content(row))
    allowed_by_key = {
        numeric_key(value): str(value)
        for value in row.get("candidate_values", [])
        if numeric_key(value) is not None
    }
    out = []
    seen = set()
    for value in parsed:
        key_value = numeric_key(value)
        if key_value is None or key_value not in allowed_by_key or key_value in seen:
            continue
        seen.add(key_value)
        out.append(allowed_by_key[key_value])
    return out[:1]


def import_votes(responses: Path, min_count: int) -> dict[tuple[str, str], list[str]]:
    votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in read_jsonl(responses):
        row_key = (row["SubjectEntity"], row["Relation"])
        for choice in parse_response_choices(row):
            votes[row_key][choice] += 1
    selected = {}
    for row_key, counter in votes.items():
        if not counter:
            continue
        choice, count = counter.most_common(1)[0]
        if count >= min_count:
            selected[row_key] = [choice]
    return selected


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    selected: dict[tuple[str, str], list[str]],
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    allowed = {key(row) for row in source_rows}
    out = deepcopy(baseline_rows)
    changes = []
    for row in out:
        row_key = key(row)
        if row_key not in allowed:
            continue
        old = canonical_objects(row)
        choice = selected.get(row_key, [])
        if mode == "replace_when_choice":
            new = choice or old
        elif mode == "intersection_when_choice":
            allowed_choice = {numeric_key(value) for value in choice}
            new = [value for value in old if numeric_key(value) in allowed_choice] if choice else old
        elif mode == "empty_when_no_choice":
            new = choice
        else:
            raise ValueError(mode)
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": "|".join(old),
                    "choice": "|".join(choice),
                    "new": "|".join(new),
                    "mode": mode,
                }
            )
    return out, changes


def write_changes(path: Path, changes: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "old", "choice", "new", "mode"], delimiter="\t")
        writer.writeheader()
        writer.writerows(changes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source-rows", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-counts", type=int, nargs="*", default=[1, 2, 3])
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    source_rows = read_jsonl(args.source_rows)
    gold_rows = read_jsonl(args.gold)
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "source_rows": str(args.source_rows),
        "responses": str(args.responses),
        "gold": str(args.gold),
        "baseline_macro_f1": base_summary["*** All Relations ***"]["macro-f1"],
        "baseline_capacity_f1": base_summary["hasCapacity"]["macro-f1"],
        "runs": [],
    }
    for min_count in args.min_counts:
        selected = import_votes(args.responses, min_count)
        for mode in ["replace_when_choice", "intersection_when_choice", "empty_when_no_choice"]:
            candidate, changes = apply_policy(baseline_rows, source_rows, selected, mode)
            stem = f"capacity_choice_min{min_count}_{mode}"
            output = args.output_dir / f"{stem}.jsonl"
            summary_path = args.output_dir / f"{stem}.summary.json"
            changes_path = args.output_dir / f"{stem}.changes.tsv"
            write_jsonl(output, candidate)
            summary = evaluate_predictions(candidate, gold_rows)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            write_changes(changes_path, changes)
            report["runs"].append(
                {
                    "name": stem,
                    "min_count": min_count,
                    "mode": mode,
                    "selected_rows": len(selected),
                    "changed_rows": len(changes),
                    "output": str(output),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "capacity_f1": summary["hasCapacity"]["macro-f1"],
                    "capacity_p": summary["hasCapacity"]["macro-p"],
                    "capacity_r": summary["hasCapacity"]["macro-r"],
                    "sha256": {
                        "output": sha256(output),
                        "summary": sha256(summary_path),
                        "changes": sha256(changes_path),
                    },
                }
            )
    report["runs"].sort(key=lambda row: (row["macro_f1"], row["capacity_f1"]), reverse=True)
    report_path = args.output_dir / "capacity_choice_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:5]}, indent=2))


if __name__ == "__main__":
    main()
