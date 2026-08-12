#!/usr/bin/env python3
"""Probe simple numeric candidate-choice sub-signals for area/capacity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, parse_object_list, read_jsonl, write_jsonl
from import_responses import raw_content


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_key(value: Any) -> str | None:
    parsed = parse_float(value)
    if parsed is None or parsed <= 0:
        return None
    return str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else f"{parsed:.8g}"


def parse_response_choices(row: dict[str, Any]) -> list[str]:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(raw_content(row))
    allowed = {numeric_key(value): str(value) for value in row.get("candidate_values", []) if numeric_key(value)}
    out = []
    seen = set()
    for value in parsed:
        nk = numeric_key(value)
        if nk is None or nk not in allowed or nk in seen:
            continue
        seen.add(nk)
        out.append(allowed[nk])
    return out[:1]


def selected_choices(responses: Path, min_count: int) -> dict[tuple[str, str], str]:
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
            selected[row_key] = choice
    return selected


def predicate_names(old: list[str], choice: str) -> list[str]:
    nums = [(parse_float(value), value) for value in old if parse_float(value) is not None]
    numbers = [num for num, _ in nums if num is not None]
    choice_num = parse_float(choice)
    if not old or choice_num is None or not numbers:
        return []
    names = []
    if numeric_key(choice) == numeric_key(old[0]):
        names.append("choice_is_first")
    if numeric_key(choice) == numeric_key(old[-1]):
        names.append("choice_is_last")
    if choice_num == min(numbers):
        names.append("choice_is_min")
    if choice_num == max(numbers):
        names.append("choice_is_max")
    if len(old) == 2:
        names.append("two_candidates")
    if len(old) >= 3:
        names.append("three_plus_candidates")
    return names


def apply_mode(old: list[str], choice: str, mode: str) -> list[str]:
    if mode == "replace_selected":
        return [choice]
    if mode == "keep_selected_drop_others":
        return [value for value in old if numeric_key(value) == numeric_key(choice)] or old
    if mode == "drop_selected":
        return [value for value in old if numeric_key(value) != numeric_key(choice)] or old
    raise ValueError(mode)


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "predicate", "mode", "old", "choice", "new"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-count", type=int, default=1)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)
    selected = selected_choices(args.responses, args.min_count)
    baseline_by_key = {key(row): canonical_objects(row) for row in baseline_rows}

    predicate_keys: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row_key, choice in selected.items():
        for name in predicate_names(baseline_by_key.get(row_key, []), choice):
            predicate_keys[name].add(row_key)

    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "responses": str(args.responses),
        "gold": str(args.gold),
        "relation": args.relation,
        "min_count": args.min_count,
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": baseline_summary[args.relation]["macro-f1"],
        "runs": [],
    }
    for predicate, row_keys in sorted(predicate_keys.items()):
        for mode in ["replace_selected", "keep_selected_drop_others", "drop_selected"]:
            candidate = deepcopy(baseline_rows)
            changes = []
            for row in candidate:
                row_key = key(row)
                if row_key not in row_keys:
                    continue
                old = canonical_objects(row)
                choice = selected.get(row_key)
                if not choice:
                    continue
                new = apply_mode(old, choice, mode)
                if new != old:
                    row["ObjectEntities"] = new
                    changes.append(
                        {
                            "SubjectEntity": row["SubjectEntity"],
                            "predicate": predicate,
                            "mode": mode,
                            "old": "|".join(old),
                            "choice": choice,
                            "new": "|".join(new),
                        }
                    )
            stem = f"numeric_choice_{args.relation}_{predicate}_{mode}"
            output = args.output_dir / f"{stem}.jsonl"
            summary_path = args.output_dir / f"{stem}.summary.json"
            changes_path = args.output_dir / f"{stem}.changes.tsv"
            write_jsonl(output, candidate)
            summary = evaluate_predictions(candidate, gold_rows)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            write_tsv(changes_path, changes)
            report["runs"].append(
                {
                    "name": stem,
                    "predicate": predicate,
                    "mode": mode,
                    "selected_rows": len(row_keys),
                    "changed_rows": len(changes),
                    "output": str(output),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "relation_f1": summary[args.relation]["macro-f1"],
                    "relation_p": summary[args.relation]["macro-p"],
                    "relation_r": summary[args.relation]["macro-r"],
                    "sha256": {
                        "output": sha256(output),
                        "summary": sha256(summary_path),
                        "changes": sha256(changes_path),
                    },
                }
            )
    report["runs"].sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)
    report_path = args.output_dir / "numeric_choice_signal_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:10]}, indent=2))


if __name__ == "__main__":
    main()
