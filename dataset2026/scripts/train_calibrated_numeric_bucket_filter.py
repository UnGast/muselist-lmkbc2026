#!/usr/bin/env python3
"""Train-calibrated numeric component filter for area/capacity prompts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_match(pred: str, gold_values: list[str], tolerance: float = 0.05) -> bool:
    pv = parse_float(pred)
    if pv is None:
        return False
    for gold in gold_values:
        gv = parse_float(gold)
        if gv is None:
            continue
        if gv == 0:
            if abs(pv) <= tolerance:
                return True
        elif abs(pv - gv) / abs(gv) <= tolerance:
            return True
    return False


def subject_type(subject: str) -> str:
    s = subject.lower()
    if any(token in s for token in ["lake", "lough", "loch", "tso", "see", "meer"]):
        return "lake"
    if any(token in s for token in ["island", "isle", "ile", "ilha", "isla", "otok"]):
        return "island_named"
    if any(token in s for token in ["saint ", "st. ", "st "]):
        return "saint_place"
    if any(token in s for token in ["republic", "kingdom", "federation"]):
        return "country_named"
    if len(subject.split()) == 1:
        return "single_token"
    return "other"


def magnitude_bucket(value: str) -> str:
    parsed = parse_float(value)
    if parsed is None or parsed <= 0 or not math.isfinite(parsed):
        return "non_numeric"
    if parsed < 0.1:
        return "lt_0p1"
    if parsed < 1:
        return "0p1_1"
    if parsed < 10:
        return "1_10"
    if parsed < 100:
        return "10_100"
    if parsed < 1000:
        return "100_1000"
    if parsed < 10000:
        return "1k_10k"
    if parsed < 100000:
        return "10k_100k"
    if parsed < 1000000:
        return "100k_1m"
    return "gte_1m"


def normalized_numeric(value: str) -> str:
    parsed = parse_float(value)
    if parsed is None:
        return ""
    return f"{parsed:.8g}"


def value_bucket(subject: str, value: str) -> tuple[str, str]:
    return subject_type(subject), magnitude_bucket(value)


def dedupe_numeric(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = normalized_numeric(value)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def filter_component(
    component_rows: list[dict[str, Any]],
    selected_buckets: set[tuple[str, str]],
    relation: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in component_rows:
        if row.get("Relation") != relation:
            continue
        subject = row["SubjectEntity"]
        values = [
            value
            for value in canonical_objects(row)
            if value_bucket(subject, value) in selected_buckets
        ]
        out.append(
            {
                "SubjectEntity": subject,
                "Relation": relation,
                "ObjectEntities": dedupe_numeric(values),
            }
        )
    return out


def choose(old: list[str], component: list[str], mode: str) -> list[str]:
    if mode == "replace_covered":
        return component
    if mode == "fallback_empty":
        return component if not old and component else old
    if mode == "fallback_nonempty":
        return component if component else old
    if mode == "union":
        return dedupe_numeric(old + component)
    if mode == "intersection":
        comp = {normalized_numeric(value) for value in component}
        return [value for value in old if normalized_numeric(value) in comp]
    raise ValueError(mode)


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "Relation", "mode", "old_count", "component_count", "new_count", "old", "component", "new"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
    gold_rows: list[dict[str, Any]],
    relation: str,
    mode: str,
    output_dir: Path,
) -> dict[str, Any]:
    component_by_key = {row_key(row): canonical_objects(row) for row in component_rows}
    candidate = deepcopy(baseline_rows)
    changes: list[dict[str, Any]] = []
    for row in candidate:
        if row.get("Relation") != relation:
            continue
        key = row_key(row)
        if key not in component_by_key:
            continue
        old = canonical_objects(row)
        component = component_by_key[key]
        new = choose(old, component, mode)
        if new == old:
            continue
        row["ObjectEntities"] = new
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": relation,
                "mode": mode,
                "old_count": len(old),
                "component_count": len(component),
                "new_count": len(new),
                "old": "|".join(old),
                "component": "|".join(component),
                "new": "|".join(new),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{relation}_{mode}"
    candidate_path = output_dir / f"{stem}.jsonl"
    summary_path = output_dir / f"{stem}.summary.json"
    changes_path = output_dir / f"{stem}.changes.tsv"
    write_jsonl(candidate_path, candidate)
    write_tsv(changes_path, changes)
    summary = evaluate_predictions(candidate, gold_rows)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "mode": mode,
        "changed_rows": len(changes),
        "candidate": str(candidate_path),
        "summary": str(summary_path),
        "changes": str(changes_path),
        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
        "relation_f1": summary[relation]["macro-f1"],
        "relation_p": summary[relation]["macro-p"],
        "relation_r": summary[relation]["macro-r"],
        "sha256": {
            "candidate": sha256(candidate_path),
            "summary": sha256(summary_path),
            "changes": sha256(changes_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-component", type=Path, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-component", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--relation", default="hasArea")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--supports", default="2,3,5,8")
    parser.add_argument("--precisions", default="0.5,0.6,0.7,0.8")
    args = parser.parse_args()

    train_component = read_jsonl(args.train_component)
    train_gold = read_jsonl(args.train_gold)
    val_component = read_jsonl(args.val_component)
    baseline_rows = read_jsonl(args.baseline)
    val_gold = read_jsonl(args.val_gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gold_by_key = {row_key(row): canonical_objects(row) for row in train_gold if row.get("Relation") == args.relation}
    bucket_stats: dict[tuple[str, str], dict[str, int]] = {}
    for row in train_component:
        if row.get("Relation") != args.relation:
            continue
        gold_values = gold_by_key.get(row_key(row), [])
        for value in canonical_objects(row):
            bucket = value_bucket(row["SubjectEntity"], value)
            stats = bucket_stats.setdefault(bucket, {"pred": 0, "tp": 0})
            stats["pred"] += 1
            if numeric_match(value, gold_values):
                stats["tp"] += 1

    supports = [int(item) for item in args.supports.split(",") if item]
    precisions = [float(item) for item in args.precisions.split(",") if item]

    train_trials: list[dict[str, Any]] = []
    for support in supports:
        for precision in precisions:
            selected = {
                bucket
                for bucket, stats in bucket_stats.items()
                if stats["pred"] >= support and stats["tp"] / stats["pred"] >= precision
            }
            filtered_train = filter_component(train_component, selected, args.relation)
            train_summary = evaluate_predictions(filtered_train, [row for row in train_gold if row.get("Relation") == args.relation])
            train_trials.append(
                {
                    "min_support": support,
                    "min_precision": precision,
                    "selected_buckets": [list(bucket) for bucket in sorted(selected)],
                    "selected_bucket_count": len(selected),
                    "train_macro_f1": train_summary["*** All Relations ***"]["macro-f1"],
                    "train_relation_f1": train_summary[args.relation]["macro-f1"],
                    "train_relation_p": train_summary[args.relation]["macro-p"],
                    "train_relation_r": train_summary[args.relation]["macro-r"],
                    "train_empty_predictions": train_summary[args.relation]["#empty preds"],
                }
            )

    train_trials.sort(
        key=lambda row: (
            row["train_relation_f1"],
            row["train_relation_p"],
            -row["selected_bucket_count"],
            -row["min_support"],
            row["min_precision"],
        ),
        reverse=True,
    )
    best = train_trials[0]
    selected_buckets = {tuple(bucket) for bucket in best["selected_buckets"]}
    filtered_val = filter_component(val_component, selected_buckets, args.relation)
    filtered_component_path = args.output_dir / "val_component_train_calibrated.jsonl"
    write_jsonl(filtered_component_path, filtered_val)
    filtered_val_summary = evaluate_predictions(filtered_val, [row for row in val_gold if row.get("Relation") == args.relation])
    filtered_summary_path = args.output_dir / "val_component_train_calibrated.summary.json"
    filtered_summary_path.write_text(json.dumps(filtered_val_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    policies = [
        apply_policy(baseline_rows, filtered_val, val_gold, args.relation, mode, args.output_dir / "policies")
        for mode in ["replace_covered", "fallback_empty", "fallback_nonempty", "union", "intersection"]
    ]
    policies.sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)

    bucket_table = [
        {
            "subject_type": bucket[0],
            "magnitude_bucket": bucket[1],
            "pred": stats["pred"],
            "tp": stats["tp"],
            "precision": stats["tp"] / stats["pred"] if stats["pred"] else 0.0,
        }
        for bucket, stats in sorted(bucket_stats.items())
    ]
    report = {
        "train_component": str(args.train_component),
        "train_component_sha256": sha256(args.train_component),
        "val_component": str(args.val_component),
        "val_component_sha256": sha256(args.val_component),
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "relation": args.relation,
        "bucket_stats": bucket_table,
        "train_trials": train_trials,
        "selected_policy": best,
        "filtered_val_component": str(filtered_component_path),
        "filtered_val_component_sha256": sha256(filtered_component_path),
        "filtered_val_summary": str(filtered_summary_path),
        "filtered_val_summary_sha256": sha256(filtered_summary_path),
        "filtered_val_component_scores": {
            "macro_f1": filtered_val_summary["*** All Relations ***"]["macro-f1"],
            "relation_f1": filtered_val_summary[args.relation]["macro-f1"],
            "relation_p": filtered_val_summary[args.relation]["macro-p"],
            "relation_r": filtered_val_summary[args.relation]["macro-r"],
        },
        "validation_policy_runs": policies,
    }
    report_path = args.output_dir / "train_calibrated_numeric_bucket_filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "selected_policy": best, "top_validation": policies[:3]}, indent=2))


if __name__ == "__main__":
    main()
