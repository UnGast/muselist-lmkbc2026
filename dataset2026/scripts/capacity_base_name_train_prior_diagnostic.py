#!/usr/bin/env python3
"""Train-only venue base-name capacity prior diagnostic.

The policy is intentionally conservative: learn capacity values only from
released train rows with the same venue base name after removing a trailing
" in LOCATION" suffix. Select support/spread thresholds by train leave-one-out,
then apply the fixed setting to the current validation baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    dedupe_preserve_order,
    evaluate_matching_predictions,
    evaluate_predictions,
    normalize_string,
    parse_float,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


RELATION = "hasCapacity"
GENERIC_ROUND_VALUES = {
    1000,
    2000,
    3000,
    4000,
    5000,
    6000,
    7000,
    8000,
    9000,
    10000,
    12000,
    15000,
    20000,
    25000,
    30000,
    40000,
    50000,
    60000,
    70000,
    80000,
    100000,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def subject_base(subject: str) -> str:
    base = subject.rsplit(" in ", 1)[0] if " in " in subject else subject
    return normalize_string(base)


def first_numeric_object(row: dict[str, Any]) -> float | None:
    objects = canonical_objects(row)
    if not objects:
        return None
    return parse_float(objects[0])


def format_capacity(value: float) -> str:
    if math.isclose(value, round(value), rel_tol=0, abs_tol=1e-9):
        return str(int(round(value)))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def build_base_values(
    train_rows: list[dict[str, Any]],
    *,
    exclude_subject: str | None = None,
) -> dict[str, list[float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in train_rows:
        if row["Relation"] != RELATION:
            continue
        if exclude_subject is not None and row["SubjectEntity"] == exclude_subject:
            continue
        value = first_numeric_object(row)
        if value is None:
            continue
        values[subject_base(row["SubjectEntity"])].append(value)
    return values


def candidate_for_base(values: list[float], *, min_support: int, max_relative_spread: float) -> str | None:
    if len(values) < min_support:
        return None
    chosen = float(median(values))
    if not values:
        return None
    scale = max(abs(chosen), 1.0)
    spread = max(abs(value - chosen) / scale for value in values)
    if spread > max_relative_spread:
        return None
    return format_capacity(chosen)


def candidate_for_row(
    row: dict[str, Any],
    base_values: dict[str, list[float]],
    *,
    min_support: int,
    max_relative_spread: float,
) -> list[str]:
    candidate = candidate_for_base(
        base_values.get(subject_base(row["SubjectEntity"]), []),
        min_support=min_support,
        max_relative_spread=max_relative_spread,
    )
    return [candidate] if candidate is not None else []


def is_generic_round(objects: list[str]) -> bool:
    if len(objects) != 1:
        return False
    value = parse_float(objects[0])
    if value is None:
        return False
    return math.isclose(value, round(value), rel_tol=0, abs_tol=1e-9) and int(round(value)) in GENERIC_ROUND_VALUES


def train_leave_one_out(
    train_rows: list[dict[str, Any]],
    *,
    min_support: int,
    max_relative_spread: float,
) -> dict[str, Any]:
    capacity_rows = [row for row in train_rows if row["Relation"] == RELATION and first_numeric_object(row) is not None]
    predictions = []
    covered = 0
    for row in capacity_rows:
        base_values = build_base_values(capacity_rows, exclude_subject=row["SubjectEntity"])
        objects = candidate_for_row(
            row,
            base_values,
            min_support=min_support,
            max_relative_spread=max_relative_spread,
        )
        covered += bool(objects)
        predictions.append(prediction_row(row, objects))
    summary = evaluate_matching_predictions(predictions, capacity_rows)[RELATION]
    return {
        "min_support": min_support,
        "max_relative_spread": max_relative_spread,
        "covered": covered,
        "rows": len(capacity_rows),
        "macro_f1": summary["macro-f1"],
        "macro_p": summary["macro-p"],
        "macro_r": summary["macro-r"],
        "avg_preds": summary["avg. #preds"],
        "empty": summary["#empty preds"],
    }


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    base_values: dict[str, list[float]],
    *,
    min_support: int,
    max_relative_spread: float,
    policy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    output = []
    changes = []
    for row in baseline_rows:
        if row["Relation"] != RELATION:
            output.append(row)
            continue
        before = canonical_objects(row)
        candidate = candidate_for_row(
            row,
            base_values,
            min_support=min_support,
            max_relative_spread=max_relative_spread,
        )
        after = before
        if candidate:
            if policy == "replace_all":
                after = candidate
            elif policy == "union":
                after = dedupe_preserve_order(before + candidate)
            elif policy == "replace_if_generic_round" and is_generic_round(before):
                after = candidate
            elif policy == "fallback_empty" and not before:
                after = candidate
        out_row = prediction_row(row, after)
        output.append(out_row)
        if canonical_objects(out_row) != before:
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "before": before,
                    "candidate": candidate,
                    "after": canonical_objects(out_row),
                    "base": subject_base(row["SubjectEntity"]),
                }
            )
    return output, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("runs/api_smoke/scads_20260628_stock_empty_historical_on_validation_stack/pair2000_award70_area_support_plus_stock_empty_historical.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-supports", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--max-relative-spreads", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.10])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = read_jsonl(args.train)
    val_gold = read_jsonl(args.val_gold)
    baseline_rows = read_jsonl(args.baseline)

    train_results = []
    for min_support in args.min_supports:
        for max_relative_spread in args.max_relative_spreads:
            train_results.append(
                train_leave_one_out(
                    train_rows,
                    min_support=min_support,
                    max_relative_spread=max_relative_spread,
                )
            )
    train_results.sort(key=lambda row: (row["macro_f1"], row["macro_p"], row["covered"]), reverse=True)
    selected = train_results[0]

    base_values = build_base_values([row for row in train_rows if row["Relation"] == RELATION])
    baseline_summary = evaluate_predictions(baseline_rows, val_gold)
    policies = ["fallback_empty", "replace_if_generic_round", "union", "replace_all"]
    validation_results = []
    for policy in policies:
        predictions, changes = apply_policy(
            baseline_rows,
            base_values,
            min_support=selected["min_support"],
            max_relative_spread=selected["max_relative_spread"],
            policy=policy,
        )
        output_path = args.output_dir / f"capacity_base_name_{policy}.jsonl"
        changes_path = args.output_dir / f"capacity_base_name_{policy}.changes.json"
        summary_path = args.output_dir / f"capacity_base_name_{policy}.summary.json"
        write_jsonl(output_path, predictions)
        changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n")
        summary = evaluate_predictions(predictions, val_gold)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        validation_results.append(
            {
                "policy": policy,
                "output": str(output_path),
                "output_sha256": sha256(output_path),
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
                "changes": str(changes_path),
                "changes_sha256": sha256(changes_path),
                "changed_rows": len(changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "capacity_f1": summary[RELATION]["macro-f1"],
                "capacity_p": summary[RELATION]["macro-p"],
                "capacity_r": summary[RELATION]["macro-r"],
            }
        )
    validation_results.sort(key=lambda row: (row["macro_f1"], row["capacity_f1"]), reverse=True)

    report = {
        "experiment": "capacity_base_name_train_prior_diagnostic",
        "rules_guardrail": "Released-train labels are used only for leave-one-out threshold selection and source values; validation labels are used only for reporting after selection. No hidden/test labels, web/KB/RAG/retrieval, fine-tuning, model calls, or external facts are used.",
        "inputs": {
            "train": str(args.train),
            "train_sha256": sha256(args.train),
            "val_gold": str(args.val_gold),
            "val_gold_sha256": sha256(args.val_gold),
            "baseline": str(args.baseline),
            "baseline_sha256": sha256(args.baseline),
        },
        "baseline": {
            "macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
            "capacity_f1": baseline_summary[RELATION]["macro-f1"],
            "capacity_p": baseline_summary[RELATION]["macro-p"],
            "capacity_r": baseline_summary[RELATION]["macro-r"],
        },
        "train_leave_one_out_results": train_results,
        "selected_by_train_leave_one_out": selected,
        "validation_results_for_fixed_train_selection": validation_results,
        "decision": "rejected/no promotion unless a fixed train-selected validation policy beats baseline with a plausible non-overfit margin.",
    }
    report_path = args.output_dir / "capacity_base_name_train_prior_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    print(json.dumps({
        "report": str(report_path),
        "report_sha256": sha256(report_path),
        "selected": selected,
        "baseline_macro_f1": report["baseline"]["macro_f1"],
        "baseline_capacity_f1": report["baseline"]["capacity_f1"],
        "best_validation": validation_results[0],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
