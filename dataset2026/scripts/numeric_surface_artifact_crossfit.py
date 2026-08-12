#!/usr/bin/env python3
"""Cross-fit numeric surface-artifact pruning policies.

The policies here are deliberately narrow and deterministic. They only remove
existing numeric predictions whose surface form looks like a generated
conversion artifact, for example long binary-fraction decimal tails. No values
are added, replaced, or looked up.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

from lmkbc_utils import evaluate_matching_predictions, parse_float, read_jsonl, write_jsonl


RELATIONS = ("hasArea", "hasCapacity")
PREDICATES = (
    "frac16_nonquarter",
    "frac16",
    "frac8_nonquarter",
    "frac8",
    "frac4",
    "long_decimal",
    "any_decimal",
)
MODES = ("if_multiple", "always")
DECIMAL_RE = re.compile(r"^-?\d[\d,]*\.(\d+)$")


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def stable_fold(row: dict[str, Any], folds: int) -> int:
    digest = hashlib.sha256(f"{row['Relation']}::{row['SubjectEntity']}".encode()).hexdigest()
    return int(digest[:8], 16) % folds


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro(summary: dict[str, dict[str, float]]) -> float:
    return summary["*** All Relations ***"]["macro-f1"]


def relation_f1(summary: dict[str, dict[str, float]], relation: str) -> float:
    return summary[relation]["macro-f1"]


def filter_keys(rows: list[dict[str, Any]], keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
    return [row for row in rows if row_key(row) in keys]


def decimal_digits(raw: str) -> str:
    match = DECIMAL_RE.match(raw.strip())
    return match.group(1).rstrip("0") if match else ""


def frac_part(value: float) -> float:
    return abs(value - math.floor(value))


def near_multiple(value: float, denominator: int, tolerance: float = 1e-9) -> bool:
    frac = frac_part(value)
    nearest = round(frac * denominator) / denominator
    return abs(frac - nearest) <= tolerance and abs(frac) > tolerance


def is_quarterish(value: float) -> bool:
    return near_multiple(value, 4)


def predicate_fn(name: str) -> Callable[[str, float], bool]:
    if name == "frac16_nonquarter":
        return lambda raw, value: near_multiple(value, 16) and not is_quarterish(value)
    if name == "frac16":
        return lambda raw, value: near_multiple(value, 16)
    if name == "frac8_nonquarter":
        return lambda raw, value: near_multiple(value, 8) and not is_quarterish(value)
    if name == "frac8":
        return lambda raw, value: near_multiple(value, 8)
    if name == "frac4":
        return lambda raw, value: is_quarterish(value)
    if name == "long_decimal":
        return lambda raw, value: len(decimal_digits(raw)) >= 3
    if name == "any_decimal":
        return lambda raw, value: bool(decimal_digits(raw))
    raise ValueError(name)


def apply_policy(
    rows0: list[dict[str, Any]],
    policy: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    rows = copy.deepcopy(rows0)
    relation = policy["relation"]
    predicate = predicate_fn(policy["predicate"])
    mode = policy["mode"]
    changes: list[dict[str, str]] = []
    for row in rows:
        if row["Relation"] != relation:
            continue
        objects = [str(obj) for obj in row.get("ObjectEntities", [])]
        numeric_indexes = [
            index for index, obj in enumerate(objects) if parse_float(obj) is not None
        ]
        drop_indexes: set[int] = set()
        for index in numeric_indexes:
            value = parse_float(objects[index])
            if value is None or not predicate(objects[index], value):
                continue
            drop_indexes.add(index)
        if not drop_indexes:
            continue
        if mode == "if_multiple" and len(numeric_indexes) - len(drop_indexes) <= 0:
            continue
        if mode != "if_multiple" and mode != "always":
            raise ValueError(mode)
        new_objects = [obj for index, obj in enumerate(objects) if index not in drop_indexes]
        if new_objects == objects:
            continue
        row["ObjectEntities"] = new_objects
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "old": "|".join(objects),
                "new": "|".join(new_objects),
                "dropped": "|".join(objects[index] for index in sorted(drop_indexes)),
                "policy": f"{relation}:{policy['predicate']}:{mode}",
            }
        )
    return rows, changes


def build_policies(relations: list[str], predicates: list[str], modes: list[str]) -> list[dict[str, str]]:
    return [
        {"relation": relation, "predicate": predicate, "mode": mode}
        for relation in relations
        for predicate in predicates
        for mode in modes
    ]


def score(rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> float:
    return macro(evaluate_matching_predictions(rows, gold_rows))


def tune_greedy(
    train_rows: list[dict[str, Any]],
    train_gold: list[dict[str, Any]],
    policies: list[dict[str, str]],
    *,
    max_stages: int,
    min_gain: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    current_rows = train_rows
    current_score = score(current_rows, train_gold)
    selected: list[dict[str, Any]] = []
    for stage in range(1, max_stages + 1):
        best_score = current_score
        best_policy: dict[str, str] | None = None
        best_rows = current_rows
        best_changes: list[dict[str, str]] = []
        for policy in policies:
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
        selected.append(
            {
                **best_policy,
                "stage": stage,
                "train_before": current_score,
                "train_after": best_score,
                "train_gain": best_score - current_score,
                "train_changed_rows": len(best_changes),
                "train_dropped_values": sum(len(change["dropped"].split("|")) for change in best_changes),
            }
        )
        current_rows = best_rows
        current_score = best_score
    return current_rows, selected, current_score


def apply_stages(
    rows: list[dict[str, Any]],
    stages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    current = rows
    all_changes: list[dict[str, str]] = []
    for stage in stages:
        current, changes = apply_policy(current, stage)
        for change in changes:
            change = dict(change)
            change["stage"] = str(stage["stage"])
            all_changes.append(change)
    return current, all_changes


def write_changes(path: Path, changes: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["SubjectEntity", "Relation", "old", "new", "dropped", "policy", "stage"],
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(changes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-stages", type=int, default=2)
    parser.add_argument("--min-gain", type=float, default=0.0001)
    parser.add_argument("--relations", nargs="*", default=list(RELATIONS))
    parser.add_argument("--predicates", nargs="*", default=list(PREDICATES))
    parser.add_argument("--modes", nargs="*", default=list(MODES))
    parser.add_argument("--write-top", type=int, default=5)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold_rows = read_jsonl(args.gold)
    gold_by_key = {row_key(row): row for row in gold_rows}
    keys = sorted(set(row_key(row) for row in rows) & set(gold_by_key))
    rows = filter_keys(rows, set(keys))
    gold_rows = filter_keys(gold_rows, set(keys))

    policies = build_policies(args.relations, args.predicates, args.modes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary = evaluate_matching_predictions(rows, gold_rows)
    baseline_macro = macro(baseline_summary)

    full_runs = []
    for policy in policies:
        candidate_rows, changes = apply_policy(rows, policy)
        if not changes:
            continue
        summary = evaluate_matching_predictions(candidate_rows, gold_rows)
        result = {
            **policy,
            "changed_rows": len(changes),
            "dropped_values": sum(len(change["dropped"].split("|")) for change in changes),
            "macro_f1": macro(summary),
            "delta_macro_f1": macro(summary) - baseline_macro,
            "hasArea_f1": relation_f1(summary, "hasArea"),
            "hasCapacity_f1": relation_f1(summary, "hasCapacity"),
            "sample_changes": changes[:10],
        }
        full_runs.append((result, candidate_rows, summary, changes))

    full_runs.sort(key=lambda item: item[0]["macro_f1"], reverse=True)
    written = 0
    for result, candidate_rows, summary, changes in full_runs:
        if written >= args.write_top:
            break
        stem = f"full_rank{written + 1}_{result['relation']}_{result['predicate']}_{result['mode']}"
        pred_path = args.output_dir / f"{stem}.jsonl"
        summary_path = args.output_dir / f"{stem}.summary.json"
        changes_path = args.output_dir / f"{stem}.changes.tsv"
        write_jsonl(pred_path, candidate_rows)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        write_changes(changes_path, changes)
        result.update(
            {
                "output": str(pred_path),
                "output_sha256": file_sha(pred_path),
                "summary": str(summary_path),
                "summary_sha256": file_sha(summary_path),
                "changes": str(changes_path),
                "changes_sha256": file_sha(changes_path),
            }
        )
        written += 1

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
        heldout_summary_before = evaluate_matching_predictions(heldout_rows, heldout_gold)
        heldout_summary_after = evaluate_matching_predictions(heldout_after, heldout_gold)
        fold_report.append(
            {
                "fold": fold,
                "stage_count": len(stages),
                "stages": stages,
                "train_after": train_after,
                "heldout_before": macro(heldout_summary_before),
                "heldout_after": macro(heldout_summary_after),
                "heldout_hasArea_before": relation_f1(heldout_summary_before, "hasArea"),
                "heldout_hasArea_after": relation_f1(heldout_summary_after, "hasArea"),
                "heldout_hasCapacity_before": relation_f1(heldout_summary_before, "hasCapacity"),
                "heldout_hasCapacity_after": relation_f1(heldout_summary_after, "hasCapacity"),
                "heldout_changed_rows": len(heldout_changes),
                "heldout_dropped_values": sum(len(change["dropped"].split("|")) for change in heldout_changes),
            }
        )

    heldout_gold_all = filter_keys(gold_rows, {row_key(row) for row in heldout_rows_all})
    crossfit_summary = evaluate_matching_predictions(heldout_rows_all, heldout_gold_all)
    crossfit_pred_path = args.output_dir / "crossfit_numeric_surface_artifact.predictions.jsonl"
    crossfit_summary_path = args.output_dir / "crossfit_numeric_surface_artifact.summary.json"
    crossfit_changes_path = args.output_dir / "crossfit_numeric_surface_artifact.changes.tsv"
    write_jsonl(crossfit_pred_path, heldout_rows_all)
    crossfit_summary_path.write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False) + "\n")
    write_changes(crossfit_changes_path, heldout_changes_all)

    report = {
        "predictions": str(args.predictions),
        "gold": str(args.gold),
        "folds": args.folds,
        "max_stages": args.max_stages,
        "min_gain": args.min_gain,
        "policy_count": len(policies),
        "baseline_summary": baseline_summary,
        "full_runs": [result for result, _, __, ___ in full_runs],
        "fold_report": fold_report,
        "crossfit_summary": crossfit_summary,
        "crossfit_predictions": str(crossfit_pred_path),
        "crossfit_predictions_sha256": file_sha(crossfit_pred_path),
        "crossfit_summary_path": str(crossfit_summary_path),
        "crossfit_summary_sha256": file_sha(crossfit_summary_path),
        "crossfit_changes": str(crossfit_changes_path),
        "crossfit_changes_sha256": file_sha(crossfit_changes_path),
        "heldout_changed_rows": len(heldout_changes_all),
        "heldout_dropped_values": sum(len(change["dropped"].split("|")) for change in heldout_changes_all),
    }
    report_path = args.output_dir / "numeric_surface_artifact_crossfit_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "report_sha256": file_sha(report_path),
                "baseline_macro_f1": baseline_macro,
                "best_full_macro_f1": full_runs[0][0]["macro_f1"] if full_runs else baseline_macro,
                "crossfit_macro_f1": macro(crossfit_summary),
                "crossfit_hasArea_f1": relation_f1(crossfit_summary, "hasArea"),
                "crossfit_hasCapacity_f1": relation_f1(crossfit_summary, "hasCapacity"),
                "heldout_changed_rows": report["heldout_changed_rows"],
                "heldout_dropped_values": report["heldout_dropped_values"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
