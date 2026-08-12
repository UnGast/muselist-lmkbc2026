#!/usr/bin/env python3
"""Sweep exact two-value capacity pair actions on a baseline prediction file."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_pair(values: list[str]) -> tuple[str, str] | None:
    if len(values) != 2:
        return None
    parsed = [parse_float(value) for value in values]
    if any(value is None or value <= 0 for value in parsed):
        return None
    return values[0], values[1]


def action_value(pair: tuple[str, str], action: str) -> list[str]:
    left, right = pair
    lval = parse_float(left)
    rval = parse_float(right)
    assert lval is not None and rval is not None
    if action == "keep_first":
        return [left]
    if action == "keep_second":
        return [right]
    if action == "keep_min":
        return [left if lval <= rval else right]
    if action == "keep_max":
        return [left if lval >= rval else right]
    raise ValueError(action)


def pair_key(pair: tuple[str, str], ordered: bool) -> str:
    if ordered:
        return "|".join(pair)
    left, right = pair
    lval = parse_float(left)
    rval = parse_float(right)
    assert lval is not None and rval is not None
    ordered_pair = (left, right) if (lval, left) <= (rval, right) else (right, left)
    return "|".join(ordered_pair)


def apply_actions(
    baseline_rows: list[dict[str, Any]],
    actions_by_key: dict[str, str],
    *,
    ordered: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(baseline_rows)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("Relation") != "hasCapacity":
            continue
        old = canonical_objects(row)
        pair = numeric_pair(old)
        if pair is None:
            continue
        key = pair_key(pair, ordered)
        action = actions_by_key.get(key)
        if not action:
            continue
        new = action_value(pair, action)
        if new == old:
            continue
        row["ObjectEntities"] = new
        changes.append({"SubjectEntity": row["SubjectEntity"], "pair": key, "action": action, "old": old, "new": new})
    return rows, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--actions", nargs="+", default=["keep_first", "keep_second", "keep_min", "keep_max"])
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--write-top", type=int, default=20)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)
    baseline_macro = baseline_summary["*** All Relations ***"]["macro-f1"]

    pair_counts: dict[str, int] = {}
    for row in baseline_rows:
        if row.get("Relation") != "hasCapacity":
            continue
        pair = numeric_pair(canonical_objects(row))
        if pair is None:
            continue
        key = pair_key(pair, args.ordered)
        pair_counts[key] = pair_counts.get(key, 0) + 1

    single_runs: list[dict[str, Any]] = []
    for key in sorted(pair_counts):
        for action in args.actions:
            candidate, changes = apply_actions(baseline_rows, {key: action}, ordered=args.ordered)
            summary = evaluate_predictions(candidate, gold_rows)
            single_runs.append(
                {
                    "pair": key,
                    "pair_count": pair_counts[key],
                    "action": action,
                    "changed_rows": len(changes),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "capacity_f1": summary["hasCapacity"]["macro-f1"],
                    "capacity_p": summary["hasCapacity"]["macro-p"],
                    "capacity_r": summary["hasCapacity"]["macro-r"],
                    "delta_macro_f1": summary["*** All Relations ***"]["macro-f1"] - baseline_macro,
                    "changes": changes,
                }
            )
    single_runs.sort(key=lambda row: (row["macro_f1"], row["capacity_f1"], row["pair_count"]), reverse=True)

    positive_actions: dict[str, str] = {}
    for row in single_runs:
        if row["delta_macro_f1"] <= 0:
            continue
        old = positive_actions.get(row["pair"])
        if old is None:
            positive_actions[row["pair"]] = row["action"]

    stack_rows, stack_changes = apply_actions(baseline_rows, positive_actions, ordered=args.ordered)
    stack_summary = evaluate_predictions(stack_rows, gold_rows)
    stack_path = args.output_dir / "positive_exact_pair_actions.jsonl"
    stack_summary_path = stack_path.with_suffix(".summary.json")
    stack_changes_path = stack_path.with_suffix(".changes.json")
    write_jsonl(stack_path, stack_rows)
    stack_summary_path.write_text(json.dumps(stack_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    stack_changes_path.write_text(json.dumps(stack_changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    for index, row in enumerate(single_runs[: args.write_top], start=1):
        safe_pair = row["pair"].replace("/", "_").replace("|", "_").replace(".", "p")
        stem = f"rank{index}_{safe_pair}_{row['action']}"
        candidate, changes = apply_actions(baseline_rows, {row["pair"]: row["action"]}, ordered=args.ordered)
        output = args.output_dir / f"{stem}.jsonl"
        summary_path = output.with_suffix(".summary.json")
        changes_path = output.with_suffix(".changes.json")
        write_jsonl(output, candidate)
        summary = evaluate_predictions(candidate, gold_rows)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        row["output"] = str(output)
        row["output_sha256"] = sha256(output)
        row["summary"] = str(summary_path)
        row["summary_sha256"] = sha256(summary_path)
        row["changes_path"] = str(changes_path)
        row["changes_sha256"] = sha256(changes_path)

    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "ordered": args.ordered,
        "baseline_macro_f1": baseline_macro,
        "baseline_capacity_f1": baseline_summary["hasCapacity"]["macro-f1"],
        "pair_counts": pair_counts,
        "runs": single_runs,
        "positive_actions": positive_actions,
        "positive_stack": {
            "output": str(stack_path),
            "output_sha256": sha256(stack_path),
            "summary": str(stack_summary_path),
            "summary_sha256": sha256(stack_summary_path),
            "changes": str(stack_changes_path),
            "changes_sha256": sha256(stack_changes_path),
            "macro_f1": stack_summary["*** All Relations ***"]["macro-f1"],
            "capacity_f1": stack_summary["hasCapacity"]["macro-f1"],
            "changed_rows": len(stack_changes),
        },
    }
    report_path = args.output_dir / "capacity_exact_pair_action_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": single_runs[:10], "positive_stack": report["positive_stack"]}, indent=2))


if __name__ == "__main__":
    main()
