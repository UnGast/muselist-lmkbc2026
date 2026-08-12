#!/usr/bin/env python3
"""Train-derived numeric shape guardrails for current area/capacity predictions.

This diagnostic learns only from released-train gold numeric strings. It then
applies fixed deletion-only shape policies to a validation prediction file and
uses validation labels only for scoring the fixed outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


NUMERIC_RELATIONS = ("hasArea", "hasCapacity")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def decimal_places(text: str) -> int:
    cleaned = str(text).strip().replace(",", "")
    if "e" in cleaned.lower():
        value = parse_float(cleaned)
        if value is None:
            return 99
        cleaned = f"{value:.12f}".rstrip("0").rstrip(".")
    if "." not in cleaned:
        return 0
    return len(cleaned.split(".", 1)[1].rstrip("0"))


def magnitude_bucket(value: float) -> str:
    if value <= 0 or not math.isfinite(value):
        return "nonpositive"
    if value < 0.01:
        return "lt_0p01"
    if value < 0.1:
        return "0p01_0p1"
    if value < 1:
        return "0p1_1"
    if value < 10:
        return "1_10"
    if value < 100:
        return "10_100"
    if value < 1000:
        return "100_1k"
    if value < 10000:
        return "1k_10k"
    if value < 100000:
        return "10k_100k"
    if value < 1000000:
        return "100k_1m"
    return "gte_1m"


def trailing_zero_bucket(text: str) -> str:
    value = parse_float(text)
    if value is None or abs(value - round(value)) > 1e-9:
        return "decimal"
    integer = abs(int(round(value)))
    if integer == 0:
        return "zero"
    zeros = 0
    while integer % 10 == 0:
        zeros += 1
        integer //= 10
    if zeros >= 4:
        return "z4plus"
    return f"z{zeros}"


def shape_key(text: str) -> tuple[str, int, str]:
    value = parse_float(text)
    if value is None:
        return ("non_numeric", 99, "non_numeric")
    return (magnitude_bucket(value), decimal_places(text), trailing_zero_bucket(text))


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def train_stats(train_rows: list[dict[str, Any]], relation: str) -> dict[str, Any]:
    values: list[float] = []
    decimal_counts: list[int] = []
    shape_counts: Counter[tuple[str, int, str]] = Counter()
    total_values = 0
    for row in train_rows:
        if row.get("Relation") != relation:
            continue
        for obj in canonical_objects(row):
            value = parse_float(obj)
            if value is None:
                continue
            total_values += 1
            values.append(value)
            decimal_counts.append(decimal_places(obj))
            shape_counts[shape_key(obj)] += 1
    return {
        "relation": relation,
        "total_values": total_values,
        "min_value": min(values) if values else None,
        "max_value": max(values) if values else None,
        "q001_value": quantile(values, 0.001),
        "q005_value": quantile(values, 0.005),
        "q995_value": quantile(values, 0.995),
        "q999_value": quantile(values, 0.999),
        "decimal_q95": int(quantile(decimal_counts, 0.95)),
        "decimal_q99": int(quantile(decimal_counts, 0.99)),
        "shape_counts": shape_counts,
    }


def policy_passes(value_text: str, stats: dict[str, Any], policy: dict[str, Any]) -> bool:
    value = parse_float(value_text)
    if value is None or value <= 0:
        return False
    if policy.get("range") == "minmax":
        if value < stats["min_value"] or value > stats["max_value"]:
            return False
    elif policy.get("range") == "q001_q999":
        if value < stats["q001_value"] or value > stats["q999_value"]:
            return False
    elif policy.get("range") == "q005_q995":
        if value < stats["q005_value"] or value > stats["q995_value"]:
            return False

    decimal_cap = policy.get("decimal_cap")
    if decimal_cap is not None and decimal_places(value_text) > decimal_cap:
        return False

    min_shape_support = policy.get("min_shape_support")
    if min_shape_support is not None and stats["shape_counts"][shape_key(value_text)] < min_shape_support:
        return False
    return True


def relation_train_retention(train_rows: list[dict[str, Any]], stats: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    kept = 0
    total = 0
    row_kept = 0
    row_total = 0
    for row in train_rows:
        if row.get("Relation") != stats["relation"]:
            continue
        values = [obj for obj in canonical_objects(row) if parse_float(obj) is not None]
        if not values:
            continue
        row_total += 1
        row_has_kept = False
        for value in values:
            total += 1
            if policy_passes(value, stats, policy):
                kept += 1
                row_has_kept = True
        row_kept += int(row_has_kept)
    return {
        "train_value_retention": kept / total if total else 0.0,
        "train_row_retention": row_kept / row_total if row_total else 0.0,
        "train_values_kept": kept,
        "train_values_total": total,
        "train_rows_with_any_kept": row_kept,
        "train_rows_total": row_total,
    }


def make_policies(stats: dict[str, Any]) -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = []
    for range_name in ("none", "minmax", "q001_q999", "q005_q995"):
        for cap_name, cap in (
            ("none", None),
            ("q99", stats["decimal_q99"]),
            ("q95", stats["decimal_q95"]),
            ("2", 2),
            ("1", 1),
            ("0", 0),
        ):
            for support in (None, 2, 3, 5, 10):
                policy = {
                    "name": f"{range_name}_dec{cap_name}_shape{support or 1}",
                    "range": None if range_name == "none" else range_name,
                    "decimal_cap": cap,
                    "min_shape_support": support,
                }
                policies.append(policy)
    return policies


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    gold_rows: list[dict[str, Any]],
    stats_by_relation: dict[str, dict[str, Any]],
    policy_by_relation: dict[str, dict[str, Any]],
    mode: str,
    output_dir: Path,
    rank: int,
) -> dict[str, Any]:
    candidate = deepcopy(baseline_rows)
    changes: list[dict[str, Any]] = []
    for row in candidate:
        relation = row.get("Relation")
        if relation not in policy_by_relation:
            continue
        old = canonical_objects(row)
        stats = stats_by_relation[relation]
        policy = policy_by_relation[relation]
        new = [value for value in old if policy_passes(value, stats, policy)]
        if mode == "fallback_if_empty" and old and not new:
            new = old
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "policy": policy["name"],
                    "old": old,
                    "new": new,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    rel_part = "_".join(f"{rel}-{policy_by_relation[rel]['name']}" for rel in sorted(policy_by_relation))
    stem = f"rank{rank}_{mode}_{rel_part}".replace(".", "p")
    pred_path = output_dir / f"{stem}.jsonl"
    summary_path = output_dir / f"{stem}.summary.json"
    changes_path = output_dir / f"{stem}.changes.json"
    write_jsonl(pred_path, candidate)
    summary = evaluate_predictions(candidate, gold_rows)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "mode": mode,
        "rank": rank,
        "policies": {rel: policy_by_relation[rel] for rel in sorted(policy_by_relation)},
        "changed_rows": len(changes),
        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
        "area_f1": summary["hasArea"]["macro-f1"],
        "capacity_f1": summary["hasCapacity"]["macro-f1"],
        "predictions": str(pred_path),
        "summary": str(summary_path),
        "changes": str(changes_path),
        "sha256": {
            "predictions": sha256(pred_path),
            "summary": sha256(summary_path),
            "changes": sha256(changes_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-train-value-retention", type=float, default=0.99)
    parser.add_argument("--min-train-row-retention", type=float, default=0.99)
    parser.add_argument("--top-k", type=int, default=12)
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    train_rows = read_jsonl(args.train)
    gold_rows = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    stats_by_relation = {relation: train_stats(train_rows, relation) for relation in NUMERIC_RELATIONS}

    relation_policy_reports: dict[str, list[dict[str, Any]]] = {}
    for relation in NUMERIC_RELATIONS:
        stats = stats_by_relation[relation]
        reports = []
        for policy in make_policies(stats):
            retention = relation_train_retention(train_rows, stats, policy)
            val_values = 0
            val_dropped = 0
            val_rows_changed = 0
            for row in baseline_rows:
                if row.get("Relation") != relation:
                    continue
                old = canonical_objects(row)
                new = [value for value in old if policy_passes(value, stats, policy)]
                val_values += len(old)
                val_dropped += len(old) - len(new)
                val_rows_changed += int(new != old)
            reports.append(
                {
                    "policy": policy,
                    **retention,
                    "validation_pred_values": val_values,
                    "validation_values_dropped_without_fallback": val_dropped,
                    "validation_rows_changed_without_fallback": val_rows_changed,
                }
            )
        reports.sort(
            key=lambda item: (
                item["train_value_retention"] >= args.min_train_value_retention,
                item["train_row_retention"] >= args.min_train_row_retention,
                item["validation_values_dropped_without_fallback"],
                item["train_value_retention"],
                item["train_row_retention"],
            ),
            reverse=True,
        )
        relation_policy_reports[relation] = reports

    eligible: dict[str, list[dict[str, Any]]] = {}
    for relation, reports in relation_policy_reports.items():
        eligible[relation] = [
            report
            for report in reports
            if report["train_value_retention"] >= args.min_train_value_retention
            and report["train_row_retention"] >= args.min_train_row_retention
            and report["validation_values_dropped_without_fallback"] > 0
        ][: args.top_k]

    candidate_reports = []
    rank = 0
    for relation in NUMERIC_RELATIONS:
        for policy_report in eligible[relation]:
            for mode in ("fallback_if_empty", "allow_empty"):
                rank += 1
                candidate_reports.append(
                    apply_policy(
                        baseline_rows,
                        gold_rows,
                        stats_by_relation,
                        {relation: policy_report["policy"]},
                        mode,
                        args.output_dir,
                        rank,
                    )
                    | {"train_policy_report": {relation: policy_report}}
                )

    for area_report in eligible["hasArea"][:3]:
        for capacity_report in eligible["hasCapacity"][:3]:
            for mode in ("fallback_if_empty", "allow_empty"):
                rank += 1
                candidate_reports.append(
                    apply_policy(
                        baseline_rows,
                        gold_rows,
                        stats_by_relation,
                        {
                            "hasArea": area_report["policy"],
                            "hasCapacity": capacity_report["policy"],
                        },
                        mode,
                        args.output_dir,
                        rank,
                    )
                    | {"train_policy_report": {"hasArea": area_report, "hasCapacity": capacity_report}}
                )

    candidate_reports.sort(key=lambda item: (item["macro_f1"], item["area_f1"], item["capacity_f1"]), reverse=True)

    report = {
        "baseline": str(args.baseline),
        "train": str(args.train),
        "gold": str(args.gold),
        "baseline_macro_f1": base_summary["*** All Relations ***"]["macro-f1"],
        "baseline_area_f1": base_summary["hasArea"]["macro-f1"],
        "baseline_capacity_f1": base_summary["hasCapacity"]["macro-f1"],
        "min_train_value_retention": args.min_train_value_retention,
        "min_train_row_retention": args.min_train_row_retention,
        "train_stats": {
            rel: {key: value for key, value in stats.items() if key != "shape_counts"}
            | {"shape_counts": {"|".join(map(str, k)): v for k, v in stats["shape_counts"].most_common()}}
            for rel, stats in stats_by_relation.items()
        },
        "relation_policy_reports": relation_policy_reports,
        "candidate_reports": candidate_reports,
    }
    report_path = args.output_dir / "train_numeric_shape_guardrail_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    print(f"Baseline macro-F1: {report['baseline_macro_f1']:.10f}")
    print("Top fixed-policy validation scores:")
    print("macro_f1 area_f1 capacity_f1 changed mode policies")
    for item in candidate_reports[:20]:
        policies = ",".join(f"{rel}:{policy['name']}" for rel, policy in item["policies"].items())
        print(
            f"{item['macro_f1']:.10f} {item['area_f1']:.10f} {item['capacity_f1']:.10f} "
            f"{item['changed_rows']:7d} {item['mode']} {policies}"
        )
    print(f"Wrote {report_path}")
    print(f"SHA-256: {sha256(report_path)}")


if __name__ == "__main__":
    main()
