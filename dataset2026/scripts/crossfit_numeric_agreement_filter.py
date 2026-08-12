#!/usr/bin/env python3
"""Cross-fit numeric agreement-filter policy selection."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from compare_candidate_robustness import stable_fold
from filter_numeric_by_agreement import near, numeric_values, parse_label_path
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def filter_rows(rows: list[dict[str, Any]], keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
    return [row for row in rows if row_key(row) in keys]


def source_values(paths: list[tuple[str, Path]], relation: str) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for label, path in paths:
        by_subject: dict[str, list[float]] = defaultdict(list)
        for row in read_jsonl(path):
            if row.get("Relation") != relation:
                continue
            by_subject[row["SubjectEntity"]].extend(numeric_values(row.get("raw", "")))
        out[label] = by_subject
    return out


def apply_policy(
    rows0: list[dict[str, Any]],
    relation: str,
    values_by_source: dict[str, dict[str, list[float]]],
    tolerance: float,
    min_sources: int,
    mode: str,
) -> tuple[list[dict[str, Any]], int]:
    rows = copy.deepcopy(rows0)
    changed = 0
    for row in rows:
        if row["Relation"] != relation:
            continue
        old = canonical_objects(row)
        kept = []
        for item in old:
            value = parse_float(item)
            if value is None:
                continue
            support_count = 0
            for values_by_subject in values_by_source.values():
                values = values_by_subject.get(row["SubjectEntity"], [])
                if any(near(value, other, tolerance) for other in values):
                    support_count += 1
            if support_count >= min_sources:
                kept.append(item)
        if mode == "filter_fallback_original" and not kept:
            kept = old
        if kept != old:
            changed += 1
            row["ObjectEntities"] = kept
    return rows, changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--source", type=parse_label_path, action="append", required=True)
    parser.add_argument("--tolerances", type=float, nargs="*", default=[0.05, 0.1, 0.2, 0.33, 0.5, 0.75, 1.0])
    parser.add_argument("--min-sources", type=int, nargs="*", default=[1])
    parser.add_argument("--modes", nargs="*", default=["filter_fallback_original", "filter_keep_empty"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    gold = read_jsonl(args.gold)
    keys = sorted({row_key(row) for row in rows if row["Relation"] == args.relation})
    values_by_source = source_values(args.source, args.relation)
    baseline_summary = evaluate_predictions(rows, gold)
    policies = []
    for tolerance in args.tolerances:
        for min_sources in args.min_sources:
            for mode in args.modes:
                candidate, changed = apply_policy(rows, args.relation, values_by_source, tolerance, min_sources, mode)
                summary = evaluate_predictions(candidate, gold)
                policies.append(
                    {
                        "tolerance": tolerance,
                        "min_sources": min_sources,
                        "mode": mode,
                        "changed_rows": changed,
                        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                        "relation_f1": summary[args.relation]["macro-f1"],
                    }
                )

    heldout_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    fold_report = []
    for fold in range(args.folds):
        heldout_keys = {key for key in keys if stable_fold({"SubjectEntity": key[0], "Relation": key[1]}, args.folds) == fold}
        train_keys = set(keys) - heldout_keys
        best = None
        best_train_score = -1.0
        for policy in policies:
            candidate, _ = apply_policy(
                rows,
                args.relation,
                values_by_source,
                policy["tolerance"],
                policy["min_sources"],
                policy["mode"],
            )
            train_rows = filter_rows(candidate, train_keys)
            train_gold = filter_rows(gold, train_keys)
            train_score = evaluate_predictions(train_rows, train_gold)[args.relation]["macro-f1"]
            if train_score > best_train_score:
                best_train_score = train_score
                best = policy
        assert best is not None
        candidate, changed = apply_policy(
            rows,
            args.relation,
            values_by_source,
            best["tolerance"],
            best["min_sources"],
            best["mode"],
        )
        heldout_rows = filter_rows(candidate, heldout_keys)
        heldout_gold = filter_rows(gold, heldout_keys)
        heldout_score = evaluate_predictions(heldout_rows, heldout_gold)[args.relation]["macro-f1"]
        for row in heldout_rows:
            heldout_by_key[row_key(row)] = row
        fold_report.append(
            {
                "fold": fold,
                "chosen": best,
                "train_relation_f1": best_train_score,
                "heldout_relation_f1": heldout_score,
                "global_changed_rows_for_policy": changed,
                "heldout_rows": len(heldout_rows),
            }
        )

    crossfit_rows = []
    for row in rows:
        if row["Relation"] == args.relation:
            crossfit_rows.append(heldout_by_key[row_key(row)])
        else:
            crossfit_rows.append(row)
    prediction_path = args.output.with_suffix(".predictions.jsonl")
    summary_path = args.output.with_suffix(".summary.json")
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(prediction_path, crossfit_rows)
    crossfit_summary = evaluate_predictions(crossfit_rows, gold)
    summary_path.write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "gold": str(args.gold),
        "relation": args.relation,
        "sources": [{"label": label, "path": str(path), "sha256": sha256(path)} for label, path in args.source],
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": baseline_summary[args.relation]["macro-f1"],
        "policies": sorted(policies, key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True),
        "fold_report": fold_report,
        "crossfit_predictions": str(prediction_path),
        "crossfit_predictions_sha256": sha256(prediction_path),
        "crossfit_summary": str(summary_path),
        "crossfit_summary_sha256": sha256(summary_path),
        "crossfit_macro_f1": crossfit_summary["*** All Relations ***"]["macro-f1"],
        "crossfit_relation_f1": crossfit_summary[args.relation]["macro-f1"],
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(args.output), "report_sha256": sha256(args.output), "crossfit_macro_f1": report["crossfit_macro_f1"], "crossfit_relation_f1": report["crossfit_relation_f1"], "top_policy": report["policies"][0]}, indent=2))


if __name__ == "__main__":
    main()
