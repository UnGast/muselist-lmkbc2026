#!/usr/bin/env python3
"""Probe simple Qwen capacity-choice sub-signals.

This is a diagnostics script. It evaluates fixed predicates over the local
Qwen3-0.6B capacity-choice responses, but any positive result should be treated
as a validation/leaderboard probe unless supported by robustness evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from compare_candidate_robustness import stable_fold
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl
from sweep_capacity_choice_policy import key, numeric_key, parse_response_choices


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "predicate", "mode", "old", "choice", "new"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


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
    values = [(parse_float(value), value) for value in old if parse_float(value) is not None]
    numbers = [number for number, _ in values if number is not None]
    choice_num = parse_float(choice)
    if not values or choice_num is None:
        return []
    names = []
    if choice == old[0]:
        names.append("choice_is_first")
    if choice == old[-1]:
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


def average_capacity_f1(candidate_rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> float:
    return evaluate_predictions(candidate_rows, gold_rows)["hasCapacity"]["macro-f1"]


def filter_rows(rows: list[dict[str, Any]], fold: int, folds: int, keep_fold: bool) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        row_fold = stable_fold(row, folds)
        if (row_fold == fold) == keep_fold:
            out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--folds", type=int, default=5)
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
        "min_count": args.min_count,
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_capacity_f1": baseline_summary["hasCapacity"]["macro-f1"],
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
            stem = f"qwen0p6_capacity_{predicate}_{mode}"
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

    candidate_rows_by_name = {run["name"]: read_jsonl(run["output"]) for run in report["runs"]}
    fold_choices = []
    crossfit_rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    gold_capacity = [row for row in gold_rows if row["Relation"] == "hasCapacity"]
    baseline_capacity_rows = [row for row in baseline_rows if row["Relation"] == "hasCapacity"]
    for fold in range(args.folds):
        train_gold = filter_rows(gold_capacity, fold, args.folds, keep_fold=False)
        heldout_gold = filter_rows(gold_capacity, fold, args.folds, keep_fold=True)
        ranked = []
        for run in report["runs"]:
            rows = [row for row in candidate_rows_by_name[run["name"]] if row["Relation"] == "hasCapacity"]
            train_rows = filter_rows(rows, fold, args.folds, keep_fold=False)
            ranked.append((average_capacity_f1(train_rows, train_gold), run["name"]))
        ranked.sort(reverse=True)
        train_score, chosen_name = ranked[0]
        chosen_rows = [row for row in candidate_rows_by_name[chosen_name] if row["Relation"] == "hasCapacity"]
        heldout_rows = filter_rows(chosen_rows, fold, args.folds, keep_fold=True)
        heldout_score = average_capacity_f1(heldout_rows, heldout_gold)
        for row in heldout_rows:
            crossfit_rows_by_key[key(row)] = row
        fold_choices.append(
            {
                "fold": fold,
                "chosen": chosen_name,
                "train_capacity_f1": train_score,
                "heldout_capacity_f1": heldout_score,
                "heldout_rows": len(heldout_rows),
            }
        )
    crossfit_capacity_rows = [crossfit_rows_by_key[key(row)] for row in baseline_capacity_rows]
    baseline_non_capacity = [row for row in baseline_rows if row["Relation"] != "hasCapacity"]
    crossfit_full = baseline_non_capacity + crossfit_capacity_rows
    crossfit_path = args.output_dir / "qwen0p6_capacity_signal_crossfit_selection.jsonl"
    write_jsonl(crossfit_path, crossfit_full)
    crossfit_summary = evaluate_predictions(crossfit_full, gold_rows)
    crossfit_summary_path = args.output_dir / "qwen0p6_capacity_signal_crossfit_selection.summary.json"
    crossfit_summary_path.write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    report["crossfit_selection"] = {
        "folds": args.folds,
        "fold_choices": fold_choices,
        "output": str(crossfit_path),
        "summary": str(crossfit_summary_path),
        "macro_f1": crossfit_summary["*** All Relations ***"]["macro-f1"],
        "capacity_f1": crossfit_summary["hasCapacity"]["macro-f1"],
        "sha256": {
            "output": sha256(crossfit_path),
            "summary": sha256(crossfit_summary_path),
        },
    }
    report_path = args.output_dir / "qwen_capacity_choice_signal_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:10]}, indent=2))


if __name__ == "__main__":
    main()
