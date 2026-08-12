#!/usr/bin/env python3
"""Train-select saved response variants, then transfer fixed policy to validation.

This is a guardrail against validation-only tuning: response files are parsed and
aggregated on released train first. The selected file/min-count/threshold is then
applied to the paired validation response file and evaluated only for reporting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    NUMERIC_RELATIONS,
    aggregate_samples,
    canonical_objects,
    evaluate_matching_predictions,
    evaluate_predictions,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def parse_saved_response_row(row: dict[str, Any]) -> list[str]:
    raw = raw_content(row)
    parsed = parse_object_list(raw)
    if row.get("Relation") in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in parsed):
        parsed = parse_numeric_candidates(raw)
    return [str(value) for value in parsed if str(value).strip()]


def predictions_from_response_file(
    path: Path,
    *,
    relation: str,
    threshold: float,
    min_count: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    meta: dict[tuple[int, str, str], dict[str, str]] = {}
    for row in read_jsonl(path):
        if row.get("Relation") != relation:
            continue
        key = (int(row.get("row_index", 0)), row["SubjectEntity"], relation)
        grouped[key].append(parse_saved_response_row(row))
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": relation}

    rows = []
    for key in sorted(grouped):
        rows.append(
            prediction_row(
                meta[key],
                aggregate_samples(relation, grouped[key], threshold, min_count),
            )
        )
    return rows


def choose(old: list[str], component: list[str], mode: str) -> list[str]:
    if mode == "replace_covered":
        return component
    if mode == "fallback_empty":
        return component if not old and component else old
    if mode == "fallback_nonempty":
        return component if component else old
    if mode == "union":
        return old + [value for value in component if value not in old]
    if mode == "intersection":
        component_set = set(component)
        return [value for value in old if value in component_set]
    raise ValueError(mode)


def apply_component(
    baseline_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
    relation: str,
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    component_by_key = {row_key(row): canonical_objects(row) for row in component_rows}
    candidate = deepcopy(baseline_rows)
    changes = []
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
                "old": old,
                "component": component,
                "new": new,
            }
        )
    return candidate, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relation", required=True)
    parser.add_argument("--pairs", type=Path, required=True, help="JSON list of {name, train, val}.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thresholds", nargs="*", type=float, default=[0.0, 0.25, 0.5, 0.67, 1.0])
    parser.add_argument("--min-counts", nargs="*", type=int, default=[1, 2, 3])
    parser.add_argument("--precision-gate", type=float, default=None)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["fallback_empty", "fallback_nonempty", "union", "replace_covered", "intersection"],
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    relation = args.relation
    pairs = json.loads(args.pairs.read_text())
    baseline_rows = read_jsonl(args.baseline)
    train_gold_rows = read_jsonl(args.train_gold)
    val_gold_rows = read_jsonl(args.val_gold)
    baseline_summary = evaluate_predictions(baseline_rows, val_gold_rows)
    precision_gate = args.precision_gate
    if precision_gate is None:
        precision_gate = baseline_summary[relation]["macro-p"]

    train_results = []
    for pair in pairs:
        train_path = Path(pair["train"])
        for threshold in args.thresholds:
            for min_count in args.min_counts:
                rows = predictions_from_response_file(
                    train_path,
                    relation=relation,
                    threshold=threshold,
                    min_count=min_count,
                )
                if not rows:
                    continue
                summary = evaluate_matching_predictions(rows, train_gold_rows)
                rel = summary[relation]
                train_results.append(
                    {
                        "name": pair["name"],
                        "train": str(train_path),
                        "val": pair["val"],
                        "threshold": threshold,
                        "min_count": min_count,
                        "rows": len(rows),
                        "nonempty_rows": sum(1 for row in rows if canonical_objects(row)),
                        "relation_f1": rel["macro-f1"],
                        "relation_p": rel["macro-p"],
                        "relation_r": rel["macro-r"],
                    }
                )

    eligible = [
        row for row in train_results if row["nonempty_rows"] and row["relation_p"] >= precision_gate
    ]
    selected = None
    if eligible:
        selected = max(eligible, key=lambda row: (row["relation_f1"], row["relation_p"], row["relation_r"]))
    elif train_results:
        selected = max(train_results, key=lambda row: (row["relation_f1"], row["relation_p"], row["relation_r"]))

    validation_runs = []
    selected_component_path = None
    if selected:
        val_rows = predictions_from_response_file(
            Path(selected["val"]),
            relation=relation,
            threshold=selected["threshold"],
            min_count=selected["min_count"],
        )
        selected_component_path = args.output_dir / f"{relation}_{selected['name']}_selected_component.jsonl"
        write_jsonl(selected_component_path, val_rows)
        for mode in args.modes:
            candidate, changes = apply_component(baseline_rows, val_rows, relation, mode)
            stem = f"{relation}_{selected['name']}_{mode}"
            candidate_path = args.output_dir / f"{stem}.jsonl"
            summary_path = args.output_dir / f"{stem}.summary.json"
            changes_path = args.output_dir / f"{stem}.changes.json"
            write_jsonl(candidate_path, candidate)
            changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n")
            summary = evaluate_predictions(candidate, val_gold_rows)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            validation_runs.append(
                {
                    "mode": mode,
                    "changed_rows": len(changes),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "relation_f1": summary[relation]["macro-f1"],
                    "relation_p": summary[relation]["macro-p"],
                    "relation_r": summary[relation]["macro-r"],
                    "candidate": str(candidate_path),
                    "candidate_sha256": sha256(candidate_path),
                    "summary": str(summary_path),
                    "summary_sha256": sha256(summary_path),
                    "changes": str(changes_path),
                    "changes_sha256": sha256(changes_path),
                }
            )
        validation_runs.sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)

    report = {
        "relation": relation,
        "pairs_file": str(args.pairs),
        "pairs_file_sha256": sha256(args.pairs),
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation": baseline_summary[relation],
        "precision_gate": precision_gate,
        "thresholds": args.thresholds,
        "min_counts": args.min_counts,
        "selection_rule": "Select on released-train only: require nonempty and precision >= precision_gate, then maximize train F1/precision/recall; validation labels only report fixed transfer.",
        "train_results": sorted(train_results, key=lambda row: (row["relation_f1"], row["relation_p"], row["relation_r"]), reverse=True),
        "selected": selected,
        "selected_component": str(selected_component_path) if selected_component_path else None,
        "selected_component_sha256": sha256(selected_component_path) if selected_component_path else None,
        "validation_runs": validation_runs,
        "decision_hint": "reject/no promotion"
        if not validation_runs or validation_runs[0]["macro_f1"] <= baseline_summary["*** All Relations ***"]["macro-f1"]
        else "inspect before promotion",
    }
    report_path = args.output_dir / f"{relation}_train_gated_response_transfer_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "report_sha256": sha256(report_path),
                "selected": selected,
                "top_validation": validation_runs[:3],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
