#!/usr/bin/env python3
"""Cross-fit simple label-free position policies for numeric rows."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from compare_candidate_robustness import stable_fold
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl
from numeric_position_policy_sweep import choose


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def filter_rows(rows: list[dict[str, Any]], keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
    return [row for row in rows if row_key(row) in keys]


def has_multi_numeric(row: dict[str, Any]) -> bool:
    values = canonical_objects(row)
    return sum(1 for value in values if parse_float(value) is not None) > 1


def apply_policy(
    rows0: list[dict[str, Any]],
    relation: str,
    policy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(rows0)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("Relation") != relation:
            continue
        old = canonical_objects(row)
        new = choose(old, policy)
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "policy": policy,
                    "old": old,
                    "new": new,
                }
            )
    return rows, changes


def relation_f1(rows: list[dict[str, Any]], gold: list[dict[str, Any]], relation: str) -> float:
    return evaluate_predictions(rows, gold)[relation]["macro-f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-train-gain", type=float, default=0.0)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=[
            "keep_first",
            "keep_second",
            "keep_last",
            "keep_min",
            "keep_max",
            "drop_ratio_0p8_child",
            "drop_ratio_0p9_child",
            "keep_first_for_triple_variants",
        ],
    )
    args = parser.parse_args()

    rows = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    gold_by_key = {row_key(row): row for row in gold}
    keys = sorted(
        row_key(row)
        for row in rows
        if row.get("Relation") == args.relation and row_key(row) in gold_by_key
    )

    baseline_summary = evaluate_predictions(rows, gold)
    policy_inventory = []
    for policy in args.policies:
        candidate, changes = apply_policy(rows, args.relation, policy)
        summary = evaluate_predictions(candidate, gold)
        policy_inventory.append(
            {
                "policy": policy,
                "changed_rows": len(changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "relation_f1": summary[args.relation]["macro-f1"],
                "relation_p": summary[args.relation]["macro-p"],
                "relation_r": summary[args.relation]["macro-r"],
            }
        )

    heldout_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    heldout_changes_all: list[dict[str, Any]] = []
    fold_report: list[dict[str, Any]] = []
    for fold in range(args.folds):
        heldout_keys = {key for key in keys if stable_fold(gold_by_key[key], args.folds) == fold}
        train_keys = set(keys) - heldout_keys
        train_gold = filter_rows(gold, train_keys)
        heldout_gold = filter_rows(gold, heldout_keys)
        train_before = relation_f1(filter_rows(rows, train_keys), train_gold, args.relation)

        best_policy = None
        best_train_f1 = train_before
        for policy in args.policies:
            candidate, changes = apply_policy(rows, args.relation, policy)
            if not changes:
                continue
            train_rows = filter_rows(candidate, train_keys)
            train_f1 = relation_f1(train_rows, train_gold, args.relation)
            if train_f1 > best_train_f1:
                best_train_f1 = train_f1
                best_policy = policy

        if best_policy is None or best_train_f1 - train_before < args.min_train_gain:
            heldout_after = filter_rows(rows, heldout_keys)
            heldout_changes = []
            selected = None
        else:
            candidate, changes = apply_policy(rows, args.relation, best_policy)
            heldout_after = filter_rows(candidate, heldout_keys)
            heldout_changes = [change for change in changes if (change["SubjectEntity"], change["Relation"]) in heldout_keys]
            selected = {
                "policy": best_policy,
                "train_before_relation_f1": train_before,
                "train_after_relation_f1": best_train_f1,
                "train_gain": best_train_f1 - train_before,
            }

        for row in heldout_after:
            heldout_by_key[row_key(row)] = row
        heldout_changes_all.extend({**change, "fold": fold} for change in heldout_changes)
        heldout_before = filter_rows(rows, heldout_keys)
        fold_report.append(
            {
                "fold": fold,
                "selected": selected,
                "heldout_rows": len(heldout_keys),
                "heldout_multi_numeric_rows": sum(1 for row in heldout_before if has_multi_numeric(row)),
                "heldout_changed_rows": len(heldout_changes),
                "heldout_before_relation_f1": relation_f1(heldout_before, heldout_gold, args.relation),
                "heldout_after_relation_f1": relation_f1(heldout_after, heldout_gold, args.relation),
            }
        )

    crossfit_rows = []
    for row in rows:
        if row.get("Relation") == args.relation:
            crossfit_rows.append(heldout_by_key[row_key(row)])
        else:
            crossfit_rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output.with_suffix(".predictions.jsonl")
    summary_path = args.output.with_suffix(".summary.json")
    changes_path = args.output.with_suffix(".changes.json")
    write_jsonl(predictions_path, crossfit_rows)
    crossfit_summary = evaluate_predictions(crossfit_rows, gold)
    summary_path.write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    changes_path.write_text(json.dumps(heldout_changes_all, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "relation": args.relation,
        "folds": args.folds,
        "min_train_gain": args.min_train_gain,
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": baseline_summary[args.relation]["macro-f1"],
        "policy_inventory": sorted(policy_inventory, key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True),
        "fold_report": fold_report,
        "crossfit_predictions": str(predictions_path),
        "crossfit_predictions_sha256": sha256(predictions_path),
        "crossfit_summary": str(summary_path),
        "crossfit_summary_sha256": sha256(summary_path),
        "crossfit_changes": str(changes_path),
        "crossfit_changes_sha256": sha256(changes_path),
        "crossfit_macro_f1": crossfit_summary["*** All Relations ***"]["macro-f1"],
        "crossfit_relation_f1": crossfit_summary[args.relation]["macro-f1"],
        "crossfit_changed_rows": len(heldout_changes_all),
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "report": str(args.output),
                "report_sha256": sha256(args.output),
                "predictions": str(predictions_path),
                "predictions_sha256": report["crossfit_predictions_sha256"],
                "baseline_macro_f1": report["baseline_macro_f1"],
                "baseline_relation_f1": report["baseline_relation_f1"],
                "crossfit_macro_f1": report["crossfit_macro_f1"],
                "crossfit_relation_f1": report["crossfit_relation_f1"],
                "crossfit_changed_rows": report["crossfit_changed_rows"],
                "best_full_validation_policy": report["policy_inventory"][0],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
