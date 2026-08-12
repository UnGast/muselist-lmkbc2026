#!/usr/bin/env python3
"""Diagnose exact released-train subject/relation answer transfer.

This is a closed-dataset prior: if the same subject/relation appears in the
released train file, try simple ways of using the train objects on validation
or hidden/test rows. It does not inspect hidden labels.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    ROOT,
    canonical_objects,
    dedupe_preserve_order,
    evaluate_predictions,
    normalize_string,
    read_jsonl,
    write_jsonl,
)


POLICIES = ("replace_all", "replace_empty", "union", "intersection", "train_only")


def row_key(row: dict[str, Any], *, normalized: bool) -> tuple[str, str]:
    subject = row["SubjectEntity"]
    if normalized:
        subject = normalize_string(subject)
    return (subject, row["Relation"])


def build_train_map(train_rows: list[dict[str, Any]], *, normalized: bool) -> dict[tuple[str, str], list[str]]:
    train_map: dict[tuple[str, str], list[str]] = {}
    for row in train_rows:
        objects = canonical_objects(row)
        if not objects:
            continue
        key = row_key(row, normalized=normalized)
        if key in train_map:
            train_map[key] = dedupe_preserve_order(train_map[key] + objects)
        else:
            train_map[key] = dedupe_preserve_order(objects)
    return train_map


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    train_map: dict[tuple[str, str], list[str]],
    *,
    policy: str,
    normalized: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    for row in baseline_rows:
        before = canonical_objects(row)
        train_objects = train_map.get(row_key(row, normalized=normalized), [])
        after = before
        if train_objects:
            if policy == "replace_all":
                after = train_objects
            elif policy == "replace_empty":
                after = train_objects if not before else before
            elif policy == "union":
                after = dedupe_preserve_order(before + train_objects)
            elif policy == "intersection":
                train_keys = {normalize_string(value) for value in train_objects}
                after = [value for value in before if normalize_string(value) in train_keys]
            elif policy == "train_only":
                after = train_objects
            else:
                raise ValueError(policy)
        new_row = dict(row)
        new_row["ObjectEntities"] = after
        out.append(new_row)
        if after != before:
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "before": before,
                    "train": train_objects,
                    "after": after,
                }
            )
    return out, changes


def score_macro(summary: dict[str, dict[str, float]]) -> float:
    return summary["*** All Relations ***"]["macro-f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--test-baseline", type=Path)
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "test.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = read_jsonl(args.train)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)

    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_macro_f1": score_macro(baseline_summary),
        "runs": [],
    }

    for normalized in (False, True):
        train_map = build_train_map(train_rows, normalized=normalized)
        mode = "normalized_subject" if normalized else "exact_subject"
        coverage = Counter(row["Relation"] for row in baseline_rows if row_key(row, normalized=normalized) in train_map)
        for policy in POLICIES:
            predictions, changes = apply_policy(
                baseline_rows,
                train_map,
                policy=policy,
                normalized=normalized,
            )
            output = args.output_dir / f"{mode}_{policy}.jsonl"
            changes_path = args.output_dir / f"{mode}_{policy}.changes.jsonl"
            write_jsonl(output, predictions)
            write_jsonl(changes_path, changes)
            summary = evaluate_predictions(predictions, gold_rows)
            summary_path = args.output_dir / f"{mode}_{policy}.summary.json"
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

            row = {
                "mode": mode,
                "policy": policy,
                "output": str(output),
                "summary": str(summary_path),
                "changes": str(changes_path),
                "coverage_by_relation": dict(sorted(coverage.items())),
                "changed_rows": len(changes),
                "macro_f1": score_macro(summary),
                "relation_f1": {
                    relation: metrics["macro-f1"]
                    for relation, metrics in sorted(summary.items())
                    if relation != "*** All Relations ***"
                },
            }
            report["runs"].append(row)

    if args.test_baseline:
        test_rows = read_jsonl(args.test_baseline)
        for normalized in (False, True):
            train_map = build_train_map(train_rows, normalized=normalized)
            mode = "normalized_subject" if normalized else "exact_subject"
            for policy in POLICIES:
                predictions, changes = apply_policy(
                    test_rows,
                    train_map,
                    policy=policy,
                    normalized=normalized,
                )
                output = args.output_dir / f"test_{mode}_{policy}.jsonl"
                changes_path = args.output_dir / f"test_{mode}_{policy}.changes.jsonl"
                write_jsonl(output, predictions)
                write_jsonl(changes_path, changes)
                report.setdefault("test_runs", []).append(
                    {
                        "mode": mode,
                        "policy": policy,
                        "output": str(output),
                        "changes": str(changes_path),
                        "changed_rows": len(changes),
                    }
                )

    report["runs"].sort(key=lambda item: item["macro_f1"], reverse=True)
    report_path = args.output_dir / "exact_train_subject_transfer_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "top": report["runs"][:10]}, indent=2))


if __name__ == "__main__":
    main()
