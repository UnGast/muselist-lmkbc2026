#!/usr/bin/env python3
"""Evaluate award candidate-choice responses against a baseline."""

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
from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, parse_object_list, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def parse_choices(row: dict[str, Any]) -> list[str]:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(raw_content(row))
    allowed = {normalize_string(str(value)): str(value) for value in row.get("candidate_values", [])}
    out: list[str] = []
    seen: set[str] = set()
    for value in parsed:
        norm = normalize_string(str(value))
        if norm and norm in allowed and norm not in seen:
            seen.add(norm)
            out.append(allowed[norm])
    return out


def import_votes(responses: Path, min_count: int) -> dict[tuple[str, str], list[str]]:
    votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    order: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in read_jsonl(responses):
        row_key = (row["SubjectEntity"], row["Relation"])
        for choice in parse_choices(row):
            votes[row_key][choice] += 1
            if choice not in order[row_key]:
                order[row_key].append(choice)
    selected: dict[tuple[str, str], list[str]] = {}
    for row_key, counter in votes.items():
        selected[row_key] = [value for value in order[row_key] if counter[value] >= min_count]
    return selected


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    selected: dict[tuple[str, str], list[str]],
    *,
    relation: str,
    mode: str,
    cap: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = deepcopy(baseline_rows)
    changes: list[dict[str, Any]] = []
    for row in out:
        if row.get("Relation") != relation:
            continue
        old = canonical_objects(row)
        choice = selected.get(key(row), [])
        if cap > 0:
            choice = choice[:cap]
        if mode == "replace_covered":
            new = choice
        elif mode == "intersection":
            choice_norms = {normalize_string(value) for value in choice}
            new = [value for value in old if normalize_string(value) in choice_norms]
        elif mode == "fallback_nonempty":
            new = choice if choice else old
        elif mode == "union":
            new = old[:]
            seen = {normalize_string(value) for value in old}
            for value in choice:
                norm = normalize_string(value)
                if norm not in seen:
                    seen.add(norm)
                    new.append(value)
        else:
            raise ValueError(mode)
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old_count": len(old),
                    "new_count": len(new),
                    "old": "|".join(old),
                    "choice": "|".join(choice),
                    "new": "|".join(new),
                    "mode": mode,
                }
            )
    return out, changes


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "old_count", "new_count", "old", "choice", "new", "mode"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relation", default="awardWonBy")
    parser.add_argument("--min-counts", type=int, nargs="*", default=[1, 2, 3])
    parser.add_argument("--modes", nargs="*", default=["replace_covered", "intersection", "fallback_nonempty", "union"])
    parser.add_argument("--caps", type=int, nargs="*", default=[0, 5, 10, 20, 40, 80])
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "relation": args.relation,
        "baseline_macro_f1": base_summary["*** All Relations ***"]["macro-f1"],
        "baseline_award_f1": base_summary[args.relation]["macro-f1"],
        "baseline_award_p": base_summary[args.relation]["macro-p"],
        "baseline_award_r": base_summary[args.relation]["macro-r"],
        "runs": [],
    }
    for min_count in args.min_counts:
        selected = import_votes(args.responses, min_count)
        for mode in args.modes:
            for cap in args.caps:
                if mode in {"intersection", "union"} and cap != 0:
                    continue
                candidate, changes = apply_policy(
                    baseline_rows,
                    selected,
                    relation=args.relation,
                    mode=mode,
                    cap=cap,
                )
                stem = f"award_choice_min{min_count}_{mode}_cap{cap or 'all'}"
                output = args.output_dir / f"{stem}.jsonl"
                summary_path = output.with_suffix(".summary.json")
                changes_path = output.with_suffix(".changes.tsv")
                write_jsonl(output, candidate)
                summary = evaluate_predictions(candidate, gold_rows)
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
                write_tsv(changes_path, changes)
                report["runs"].append(
                    {
                        "name": stem,
                        "min_count": min_count,
                        "mode": mode,
                        "cap": cap,
                        "selected_rows": sum(1 for values in selected.values() if values),
                        "selected_values": sum(len(values) for values in selected.values()),
                        "changed_rows": len(changes),
                        "output": str(output),
                        "summary": str(summary_path),
                        "changes": str(changes_path),
                        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                        "award_f1": summary[args.relation]["macro-f1"],
                        "award_p": summary[args.relation]["macro-p"],
                        "award_r": summary[args.relation]["macro-r"],
                        "sha256": {
                            "output": sha256(output),
                            "summary": sha256(summary_path),
                            "changes": sha256(changes_path),
                        },
                    }
                )
    report["runs"].sort(key=lambda row: (row["macro_f1"], row["award_f1"], row["award_p"]), reverse=True)
    report_path = args.output_dir / "award_choice_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:10]}, indent=2))


if __name__ == "__main__":
    main()
