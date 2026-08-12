#!/usr/bin/env python3
"""Cross-fit greedy numeric ratio-prune policies.

This checks whether ratio-child pruning survives fold selection. For each fold,
the script greedily selects ratio-prune stages on the training folds only, then
applies the selected stages to the held-out fold. Hidden/test labels are never
used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl
from numeric_ratio_child_prune_diagnostic import DEFAULT_RATIOS, parse_ratio, parse_relations, prune_rows


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def stable_fold(row: dict[str, Any], folds: int) -> int:
    digest = hashlib.sha256(f"{row['Relation']}::{row['SubjectEntity']}".encode()).hexdigest()
    return int(digest[:8], 16) % folds


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def filter_keys(rows: list[dict[str, Any]], keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
    return [row for row in rows if row_key(row) in keys]


def score(rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> float:
    return evaluate_matching_predictions(rows, gold_rows)["*** All Relations ***"]["macro-f1"]


def relation_scores(rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> dict[str, float]:
    summary = evaluate_matching_predictions(rows, gold_rows)
    return {
        relation: values["macro-f1"]
        for relation, values in summary.items()
        if relation != "*** All Relations ***"
    }


def build_policy_pool(
    relations_list: list[tuple[str, ...]],
    ratios: list[tuple[float, str]],
    drops: list[str],
    tolerances: list[float],
) -> list[dict[str, Any]]:
    policies = []
    for relations in relations_list:
        for target, name in ratios:
            for drop in drops:
                for tolerance in tolerances:
                    policies.append(
                        {
                            "relations": list(relations),
                            "target": target,
                            "name": name,
                            "drop": drop,
                            "tolerance": tolerance,
                        }
                    )
    return policies


def apply_policy(rows: list[dict[str, Any]], policy: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    return prune_rows(
        rows,
        relations=tuple(policy["relations"]),
        target=float(policy["target"]),
        drop=str(policy["drop"]),
        tolerance=float(policy["tolerance"]),
    )


def tune_greedy(
    train_rows: list[dict[str, Any]],
    train_gold: list[dict[str, Any]],
    policies: list[dict[str, Any]],
    *,
    max_stages: int,
    min_gain: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    current_rows = train_rows
    current_score = score(current_rows, train_gold)
    selected = []
    for stage in range(1, max_stages + 1):
        best_score = current_score
        best_policy = None
        best_rows = current_rows
        best_changed = 0
        best_dropped = 0
        for policy in policies:
            candidate_rows, changes = apply_policy(current_rows, policy)
            if not changes:
                continue
            candidate_score = score(candidate_rows, train_gold)
            if candidate_score > best_score:
                best_score = candidate_score
                best_policy = policy
                best_rows = candidate_rows
                best_changed = len(changes)
                best_dropped = sum(len(change["dropped"].split("|")) for change in changes)
        if best_policy is None or best_score - current_score < min_gain:
            break
        selected.append(
            {
                **best_policy,
                "stage": stage,
                "train_before": current_score,
                "train_after": best_score,
                "train_gain": best_score - current_score,
                "train_changed_rows": best_changed,
                "train_dropped_values": best_dropped,
            }
        )
        current_rows = best_rows
        current_score = best_score
    return current_rows, selected, current_score


def apply_stages(rows: list[dict[str, Any]], stages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    current = rows
    all_changes: list[dict[str, str]] = []
    for stage in stages:
        current, changes = apply_policy(current, stage)
        for change in changes:
            change = dict(change)
            change["stage"] = str(stage["stage"])
            change["policy"] = f"{','.join(stage['relations'])}:{stage['name']}:{stage['drop']}:tol{stage['tolerance']}"
            all_changes.append(change)
    return current, all_changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-stages", type=int, default=2)
    parser.add_argument("--min-gain", type=float, default=0.0001)
    parser.add_argument("--relations", action="append", default=[])
    parser.add_argument("--ratios", nargs="*", default=[])
    parser.add_argument("--drops", nargs="*", default=["smaller", "larger"])
    parser.add_argument("--tolerances", type=float, nargs="*", default=[0.005, 0.01, 0.02, 0.05])
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold_rows = read_jsonl(args.gold)
    gold_by_key = {row_key(row): row for row in gold_rows}
    keys = sorted(set(row_key(row) for row in rows) & set(gold_by_key))

    relations_list = [parse_relations(raw) for raw in args.relations]
    if not relations_list:
        relations_list = [("hasArea",), ("hasCapacity",), ("hasArea", "hasCapacity")]
    ratios = [parse_ratio(raw) for raw in args.ratios] if args.ratios else DEFAULT_RATIOS
    policies = build_policy_pool(relations_list, ratios, args.drops, args.tolerances)

    baseline_rows = filter_keys(rows, set(keys))
    baseline_gold = filter_keys(gold_rows, set(keys))
    baseline_summary = evaluate_matching_predictions(baseline_rows, baseline_gold)
    heldout_rows_all: list[dict[str, Any]] = []
    heldout_changes_all: list[dict[str, str]] = []
    fold_report = []

    for fold in range(args.folds):
        heldout_keys = {key for key in keys if stable_fold(gold_by_key[key], args.folds) == fold}
        train_keys = set(keys) - heldout_keys
        train_rows = filter_keys(rows, train_keys)
        train_gold = filter_keys(gold_rows, train_keys)
        heldout_rows = filter_keys(rows, heldout_keys)
        heldout_gold = filter_keys(gold_rows, heldout_keys)

        _, stages, train_after = tune_greedy(
            train_rows,
            train_gold,
            policies,
            max_stages=args.max_stages,
            min_gain=args.min_gain,
        )
        heldout_after, heldout_changes = apply_stages(heldout_rows, stages)
        heldout_rows_all.extend(heldout_after)
        heldout_changes_all.extend(heldout_changes)
        fold_report.append(
            {
                "fold": fold,
                "stage_count": len(stages),
                "stages": stages,
                "train_after": train_after,
                "heldout_before": score(heldout_rows, heldout_gold),
                "heldout_after": score(heldout_after, heldout_gold),
                "heldout_relations_before": relation_scores(heldout_rows, heldout_gold),
                "heldout_relations_after": relation_scores(heldout_after, heldout_gold),
                "heldout_changed_rows": len(heldout_changes),
                "heldout_dropped_values": sum(len(change["dropped"].split("|")) for change in heldout_changes),
            }
        )

    heldout_gold_all = filter_keys(gold_rows, {row_key(row) for row in heldout_rows_all})
    crossfit_summary = evaluate_matching_predictions(heldout_rows_all, heldout_gold_all)
    report = {
        "predictions": str(args.predictions),
        "gold": str(args.gold),
        "folds": args.folds,
        "max_stages": args.max_stages,
        "min_gain": args.min_gain,
        "policy_count": len(policies),
        "baseline_summary": baseline_summary,
        "fold_report": fold_report,
        "crossfit_summary": crossfit_summary,
        "heldout_changed_rows": len(heldout_changes_all),
        "heldout_dropped_values": sum(len(change["dropped"].split("|")) for change in heldout_changes_all),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    predictions_path = args.output.with_suffix(".predictions.jsonl")
    summary_path = args.output.with_suffix(".summary.json")
    changes_path = args.output.with_suffix(".changes.json")
    write_jsonl(predictions_path, heldout_rows_all)
    summary_path.write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False) + "\n")
    changes_path.write_text(json.dumps(heldout_changes_all, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({
        "report": str(args.output),
        "report_sha256": file_sha(args.output),
        "predictions": str(predictions_path),
        "predictions_sha256": file_sha(predictions_path),
        "summary": str(summary_path),
        "summary_sha256": file_sha(summary_path),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "crossfit_macro_f1": crossfit_summary["*** All Relations ***"]["macro-f1"],
        "crossfit_hasArea_f1": crossfit_summary["hasArea"]["macro-f1"],
        "crossfit_hasCapacity_f1": crossfit_summary["hasCapacity"]["macro-f1"],
        "heldout_changed_rows": report["heldout_changed_rows"],
        "heldout_dropped_values": report["heldout_dropped_values"],
    }, indent=2))


if __name__ == "__main__":
    main()
