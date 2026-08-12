#!/usr/bin/env python3
"""Cross-fit exact two-value capacity pair actions.

This is a diagnostic for whether pair-action rules selected on validation folds
transfer to held-out validation rows. It is not a hidden/test selector by itself.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from compare_candidate_robustness import stable_fold
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_pair(values: list[str]) -> tuple[str, str] | None:
    if len(values) != 2:
        return None
    parsed = [parse_float(value) for value in values]
    if any(value is None or value <= 0 for value in parsed):
        return None
    return values[0], values[1]


def pair_key(pair: tuple[str, str], ordered: bool) -> str:
    if ordered:
        return "|".join(pair)
    left, right = pair
    lval = parse_float(left)
    rval = parse_float(right)
    assert lval is not None and rval is not None
    ordered_pair = (left, right) if (lval, left) <= (rval, right) else (right, left)
    return "|".join(ordered_pair)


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


def apply_actions(
    rows_in: list[dict[str, Any]],
    actions: dict[str, str],
    *,
    ordered: bool,
    allowed_keys: set[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(rows_in)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("Relation") != "hasCapacity":
            continue
        key = row_key(row)
        if allowed_keys is not None and key not in allowed_keys:
            continue
        old = canonical_objects(row)
        pair = numeric_pair(old)
        if pair is None:
            continue
        pkey = pair_key(pair, ordered)
        action = actions.get(pkey)
        if not action:
            continue
        new = action_value(pair, action)
        if new == old:
            continue
        row["ObjectEntities"] = new
        changes.append({"SubjectEntity": row["SubjectEntity"], "pair": pkey, "action": action, "old": old, "new": new})
    return rows, changes


def relation_score(rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> float:
    return evaluate_matching_predictions(rows, gold_rows)["hasCapacity"]["macro-f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--actions", nargs="+", default=["keep_first", "keep_second", "keep_min", "keep_max"])
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    gold_all = read_jsonl(args.gold)
    gold_capacity = [row for row in gold_all if row["Relation"] == "hasCapacity"]
    gold_by_key = {row_key(row): row for row in gold_capacity}
    capacity_keys = set(gold_by_key)

    pair_counts: dict[str, int] = {}
    for row in baseline_rows:
        if row.get("Relation") != "hasCapacity":
            continue
        pair = numeric_pair(canonical_objects(row))
        if pair is None:
            continue
        key = pair_key(pair, args.ordered)
        pair_counts[key] = pair_counts.get(key, 0) + 1

    fold_choices: list[dict[str, Any]] = []
    crossfit_actions_by_key: dict[tuple[str, str], dict[str, str]] = {}
    for fold in range(args.folds):
        train_keys = {key for key, gold in gold_by_key.items() if stable_fold(gold, args.folds) != fold}
        heldout_keys = {key for key, gold in gold_by_key.items() if stable_fold(gold, args.folds) == fold}
        baseline_train_rows = [row for row in baseline_rows if row_key(row) in train_keys]
        gold_train_rows = [gold_by_key[key] for key in train_keys]
        base_train_score = relation_score(baseline_train_rows, gold_train_rows)

        actions: dict[str, str] = {}
        choices = []
        for pkey in sorted(pair_counts):
            best = {"action": "", "train_f1": base_train_score, "delta": 0.0}
            for action in args.actions:
                candidate, _ = apply_actions(baseline_train_rows, {pkey: action}, ordered=args.ordered)
                score = relation_score(candidate, gold_train_rows)
                delta = score - base_train_score
                if delta > best["delta"]:
                    best = {"action": action, "train_f1": score, "delta": delta}
            if best["action"]:
                actions[pkey] = str(best["action"])
            choices.append({"pair": pkey, **best})

        crossfit_actions_by_key.update({key: actions for key in heldout_keys})
        fold_choices.append(
            {
                "fold": fold,
                "heldout_rows": len(heldout_keys),
                "train_rows": len(train_keys),
                "baseline_train_f1": base_train_score,
                "chosen_actions": actions,
                "choices": choices,
            }
        )

    crossfit_rows = copy.deepcopy(baseline_rows)
    changes: list[dict[str, Any]] = []
    for row in crossfit_rows:
        if row.get("Relation") != "hasCapacity":
            continue
        key = row_key(row)
        actions = crossfit_actions_by_key.get(key, {})
        old_row = copy.deepcopy(row)
        candidate, row_changes = apply_actions([row], actions, ordered=args.ordered)
        if row_changes:
            row["ObjectEntities"] = candidate[0]["ObjectEntities"]
            changes.extend(row_changes)
        else:
            row["ObjectEntities"] = old_row["ObjectEntities"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, crossfit_rows)
    summary = evaluate_predictions(crossfit_rows, gold_all)
    summary_path = args.output.with_suffix(".summary.json")
    changes_path = args.output.with_suffix(".changes.json")
    report_path = args.output.with_suffix(".report.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    baseline_summary = evaluate_predictions(baseline_rows, gold_all)
    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "folds": args.folds,
        "ordered": args.ordered,
        "pair_counts": pair_counts,
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_capacity_f1": baseline_summary["hasCapacity"]["macro-f1"],
        "crossfit_macro_f1": summary["*** All Relations ***"]["macro-f1"],
        "crossfit_capacity_f1": summary["hasCapacity"]["macro-f1"],
        "changed_rows": len(changes),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "summary": str(summary_path),
        "summary_sha256": sha256(summary_path),
        "changes": str(changes_path),
        "changes_sha256": sha256(changes_path),
        "fold_choices": fold_choices,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "summary": summary["hasCapacity"], "changed_rows": len(changes)}, indent=2))


if __name__ == "__main__":
    main()
