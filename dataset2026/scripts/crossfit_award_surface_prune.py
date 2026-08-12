#!/usr/bin/env python3
"""Cross-fit award surface cleanup policies.

This tests whether simple award-output artifact rules generalize. For each
fold, policies are selected on training folds only and applied to held-out
award rows. The rules use only prediction/subject string surfaces.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl
from prune_award_artifacts import (
    clean_leading_the,
    clean_value,
    is_artifact,
    is_leading_the_duplicate,
    is_lowercase_name_fragment,
    is_mixed_script_artifact,
    is_model_artifact,
    is_parenthetical_duplicate_fragment,
    is_subject_echo,
)


TITLE_PREFIX_PATTERN = re.compile(r"^(?:pope|sir|dame|dr\.?|prof\.?|professor)\s+", re.I)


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


def is_balanced_quoted(value: str) -> bool:
    text = value.strip()
    return len(text) >= 2 and text[0] == '"' and text[-1] == '"'


def unwrap_balanced_quote(value: str) -> str:
    if is_balanced_quoted(value):
        return value.strip()[1:-1].strip()
    return value


def is_short_value(value: str) -> bool:
    return len(value.strip()) <= 3


def has_digit(value: str) -> bool:
    return any(char.isdigit() for char in value)


def is_long_value(value: str) -> bool:
    return len(value.split()) >= 8


def has_title_prefix(value: str) -> bool:
    return bool(TITLE_PREFIX_PATTERN.match(value.strip()))


def build_policies() -> list[dict[str, Any]]:
    return [
        {"name": "drop_basic_artifacts", "action": "drop", "predicate": lambda v, row, vals: is_artifact(v)},
        {"name": "drop_model_artifacts", "action": "drop", "predicate": lambda v, row, vals: is_model_artifact(v)},
        {"name": "drop_mixed_script", "action": "drop", "predicate": lambda v, row, vals: is_mixed_script_artifact(v)},
        {"name": "drop_lowercase_start", "action": "drop", "predicate": lambda v, row, vals: is_lowercase_name_fragment(v)},
        {"name": "drop_subject_echo", "action": "drop", "predicate": lambda v, row, vals: is_subject_echo(v, row["SubjectEntity"])},
        {"name": "drop_balanced_quoted", "action": "drop", "predicate": lambda v, row, vals: is_balanced_quoted(v)},
        {"name": "drop_short_le3", "action": "drop", "predicate": lambda v, row, vals: is_short_value(v)},
        {"name": "drop_digit_values", "action": "drop", "predicate": lambda v, row, vals: has_digit(v)},
        {"name": "drop_long_ge8_words", "action": "drop", "predicate": lambda v, row, vals: is_long_value(v)},
        {"name": "drop_title_prefix", "action": "drop", "predicate": lambda v, row, vals: has_title_prefix(v)},
        {"name": "drop_leading_the_duplicates", "action": "drop", "predicate": lambda v, row, vals: is_leading_the_duplicate(v, vals)},
        {
            "name": "drop_parenthetical_duplicate_fragments",
            "action": "drop",
            "predicate": lambda v, row, vals: is_parenthetical_duplicate_fragment(v, vals),
        },
        {"name": "unwrap_balanced_quotes", "action": "map", "mapper": lambda v, row, vals: unwrap_balanced_quote(v)},
        {"name": "strip_org_articles", "action": "map", "mapper": lambda v, row, vals: clean_value(v, True)},
        {"name": "strip_all_leading_the", "action": "map", "mapper": lambda v, row, vals: clean_leading_the(v)},
    ]


def apply_policy(rows0: list[dict[str, Any]], policy: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    rows = copy.deepcopy(rows0)
    changes: list[dict[str, str]] = []
    for row in rows:
        if row["Relation"] != "awardWonBy":
            continue
        old_objects = canonical_objects(row)
        new_objects = []
        dropped = []
        for obj in old_objects:
            if policy["action"] == "drop":
                predicate: Callable[[str, dict[str, Any], list[str]], bool] = policy["predicate"]
                if predicate(obj, row, old_objects):
                    dropped.append(obj)
                    continue
                new_objects.append(obj)
            elif policy["action"] == "map":
                mapper: Callable[[str, dict[str, Any], list[str]], str] = policy["mapper"]
                new_objects.append(mapper(obj, row, old_objects))
            else:
                raise ValueError(policy["action"])

        deduped = []
        seen = set()
        for obj in new_objects:
            key = normalize_string(obj)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(obj)
        if deduped == old_objects:
            continue
        row["ObjectEntities"] = deduped
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "policy": policy["name"],
                "old": "|".join(old_objects),
                "new": "|".join(deduped),
                "dropped": "|".join(dropped),
            }
        )
    return rows, changes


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
    used: set[str] = set()
    for stage in range(1, max_stages + 1):
        best_score = current_score
        best_policy = None
        best_rows = current_rows
        best_changes = []
        for policy in policies:
            if policy["name"] in used:
                continue
            candidate_rows, changes = apply_policy(current_rows, policy)
            if not changes:
                continue
            candidate_score = score(candidate_rows, train_gold)
            if candidate_score > best_score:
                best_score = candidate_score
                best_policy = policy
                best_rows = candidate_rows
                best_changes = changes
        if best_policy is None or best_score - current_score < min_gain:
            break
        used.add(best_policy["name"])
        selected.append(
            {
                "stage": stage,
                "name": best_policy["name"],
                "train_before": current_score,
                "train_after": best_score,
                "train_gain": best_score - current_score,
                "train_changed_rows": len(best_changes),
            }
        )
        current_rows = best_rows
        current_score = best_score
    return current_rows, selected, current_score


def apply_stages(
    rows: list[dict[str, Any]],
    stages: list[dict[str, Any]],
    policies_by_name: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    current = rows
    all_changes: list[dict[str, str]] = []
    for stage in stages:
        current, changes = apply_policy(current, policies_by_name[stage["name"]])
        for change in changes:
            change = dict(change)
            change["stage"] = str(stage["stage"])
            all_changes.append(change)
    return current, all_changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-stages", type=int, default=3)
    parser.add_argument("--min-gain", type=float, default=0.00001)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold_rows = read_jsonl(args.gold)
    gold_by_key = {row_key(row): row for row in gold_rows}
    keys = sorted(set(row_key(row) for row in rows) & set(gold_by_key))
    policies = build_policies()
    policies_by_name = {policy["name"]: policy for policy in policies}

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
        heldout_after, heldout_changes = apply_stages(heldout_rows, stages, policies_by_name)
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
        "policy_names": [policy["name"] for policy in policies],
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
    print(json.dumps({
        "report": str(args.output),
        "report_sha256": file_sha(args.output),
        "predictions": str(predictions_path),
        "predictions_sha256": file_sha(predictions_path),
        "summary": str(summary_path),
        "summary_sha256": file_sha(summary_path),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_award_f1": baseline_summary["awardWonBy"]["macro-f1"],
        "crossfit_macro_f1": crossfit_summary["*** All Relations ***"]["macro-f1"],
        "crossfit_award_f1": crossfit_summary["awardWonBy"]["macro-f1"],
        "heldout_changed_rows": report["heldout_changed_rows"],
    }, indent=2))


if __name__ == "__main__":
    main()
