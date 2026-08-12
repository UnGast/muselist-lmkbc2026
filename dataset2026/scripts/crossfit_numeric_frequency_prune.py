#!/usr/bin/env python3
"""Cross-fit repeated numeric-value pruning policies."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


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


def parse_relations(raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def build_policy_pool(
    relations_list: list[tuple[str, ...]],
    thresholds: list[int],
) -> list[dict[str, Any]]:
    return [
        {"relations": list(relations), "threshold": threshold, "keep_sole": keep_sole}
        for relations in relations_list
        for threshold in thresholds
        for keep_sole in (False, True)
    ]


def apply_policy(rows: list[dict[str, Any]], policy: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    relations = set(policy["relations"])
    threshold = int(policy["threshold"])
    keep_sole = bool(policy["keep_sole"])
    counts: Counter[str] = Counter()
    for row in rows:
        if row["Relation"] in relations:
            for obj in row.get("ObjectEntities", []):
                counts[str(obj)] += 1
    banned = {value for value, count in counts.items() if count >= threshold}

    out = copy.deepcopy(rows)
    changes: list[dict[str, Any]] = []
    for row in out:
        if row["Relation"] not in relations:
            continue
        old = [str(obj) for obj in row.get("ObjectEntities", [])]
        if keep_sole and len(old) == 1:
            continue
        new = [obj for obj in old if obj not in banned]
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "old": old,
                    "new": new,
                    "dropped": [obj for obj in old if obj in banned],
                    "banned_values": sorted(banned),
                }
            )
    return out, changes


def tune_one(
    train_rows: list[dict[str, Any]],
    train_gold: list[dict[str, Any]],
    policies: list[dict[str, Any]],
    min_gain: float,
) -> tuple[dict[str, Any] | None, float]:
    current_score = score(train_rows, train_gold)
    best_score = current_score
    best_policy = None
    for policy in policies:
        candidate_rows, changes = apply_policy(train_rows, policy)
        if not changes:
            continue
        candidate_score = score(candidate_rows, train_gold)
        if candidate_score > best_score:
            best_score = candidate_score
            best_policy = {**policy, "train_before": current_score, "train_after": candidate_score, "train_gain": candidate_score - current_score}
    if best_policy is None or best_score - current_score < min_gain:
        return None, current_score
    return best_policy, best_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-gain", type=float, default=0.0001)
    parser.add_argument("--relations", action="append", default=[])
    parser.add_argument("--thresholds", default="2,3,4,5,6,8,10,12,15,20")
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold_rows = read_jsonl(args.gold)
    gold_by_key = {row_key(row): row for row in gold_rows}
    keys = sorted(set(row_key(row) for row in rows) & set(gold_by_key))
    relations_list = [parse_relations(raw) for raw in args.relations] or [
        ("hasCapacity",),
        ("hasArea",),
        ("hasCapacity", "hasArea"),
    ]
    thresholds = [int(value) for value in args.thresholds.split(",") if value.strip()]
    policies = build_policy_pool(relations_list, thresholds)

    baseline_rows = filter_keys(rows, set(keys))
    baseline_gold = filter_keys(gold_rows, set(keys))
    baseline_summary = evaluate_matching_predictions(baseline_rows, baseline_gold)

    heldout_rows_all: list[dict[str, Any]] = []
    heldout_changes_all: list[dict[str, Any]] = []
    fold_report: list[dict[str, Any]] = []
    for fold in range(args.folds):
        heldout_keys = {key for key in keys if stable_fold(gold_by_key[key], args.folds) == fold}
        train_keys = set(keys) - heldout_keys
        train_rows = filter_keys(rows, train_keys)
        train_gold = filter_keys(gold_rows, train_keys)
        heldout_rows = filter_keys(rows, heldout_keys)
        heldout_gold = filter_keys(gold_rows, heldout_keys)

        policy, train_after = tune_one(train_rows, train_gold, policies, args.min_gain)
        if policy is None:
            heldout_after, heldout_changes = heldout_rows, []
        else:
            heldout_after, heldout_changes = apply_policy(heldout_rows, policy)
            for change in heldout_changes:
                change["fold"] = fold
                change["policy"] = policy
        heldout_rows_all.extend(heldout_after)
        heldout_changes_all.extend(heldout_changes)
        fold_report.append(
            {
                "fold": fold,
                "policy": policy,
                "train_after": train_after,
                "heldout_before": score(heldout_rows, heldout_gold),
                "heldout_after": score(heldout_after, heldout_gold),
                "heldout_relations_before": relation_scores(heldout_rows, heldout_gold),
                "heldout_relations_after": relation_scores(heldout_after, heldout_gold),
                "heldout_changed_rows": len(heldout_changes),
            }
        )

    heldout_gold_all = filter_keys(gold_rows, {row_key(row) for row in heldout_rows_all})
    crossfit_summary = evaluate_matching_predictions(heldout_rows_all, heldout_gold_all)
    report = {
        "predictions": str(args.predictions),
        "gold": str(args.gold),
        "folds": args.folds,
        "min_gain": args.min_gain,
        "policy_count": len(policies),
        "baseline_summary": baseline_summary,
        "fold_report": fold_report,
        "crossfit_summary": crossfit_summary,
        "heldout_changed_rows": len(heldout_changes_all),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    predictions_path = args.output.with_suffix(".predictions.jsonl")
    summary_path = args.output.with_suffix(".summary.json")
    changes_path = args.output.with_suffix(".changes.json")
    write_jsonl(predictions_path, heldout_rows_all)
    summary_path.write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False) + "\n")
    changes_path.write_text(json.dumps(heldout_changes_all, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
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
                "heldout_changed_rows": len(heldout_changes_all),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
