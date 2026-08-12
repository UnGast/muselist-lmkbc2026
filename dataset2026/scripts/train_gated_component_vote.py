#!/usr/bin/env python3
"""Train-gated voting over paired train/validation component files."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    NUMERIC_RELATIONS,
    canonical_objects,
    evaluate_matching_predictions,
    evaluate_predictions,
    normalize_string,
    parse_float,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def value_key(value: str, numeric: bool) -> str:
    if numeric:
        parsed = parse_float(value)
        if parsed is not None:
            return f"{parsed:.8g}"
    return normalize_string(value)


def load_relation(path: Path, relation: str) -> dict[tuple[str, str], list[str]]:
    return {
        row_key(row): canonical_objects(row)
        for row in read_jsonl(path)
        if row.get("Relation") == relation
    }


def dedupe(values: list[str], numeric: bool) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = value_key(value, numeric)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def build_vote_component(
    template_rows: list[dict[str, Any]],
    sources: list[dict[tuple[str, str], list[str]]],
    relation: str,
    min_source_votes: int,
) -> list[dict[str, Any]]:
    numeric = relation in NUMERIC_RELATIONS
    out: list[dict[str, Any]] = []
    for row in template_rows:
        if row.get("Relation") != relation:
            continue
        key = row_key(row)
        counts: Counter[str] = Counter()
        display: dict[str, str] = {}
        for source in sources:
            source_values = dedupe(source.get(key, []), numeric)
            for value in source_values:
                vote_key = value_key(value, numeric)
                if not vote_key:
                    continue
                counts[vote_key] += 1
                display.setdefault(vote_key, value)
        if numeric:
            winners = [key for key, count in counts.items() if count >= min_source_votes]
            objects = [display[max(winners, key=lambda key: counts[key])]] if winners else []
        else:
            objects = [display[key] for key, count in counts.items() if count >= min_source_votes]
            objects = sorted(objects, key=normalize_string)
        out.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": relation,
                "ObjectEntities": objects,
            }
        )
    return out


def merge_values(old: list[str], component: list[str], mode: str, numeric: bool) -> list[str]:
    if mode == "replace_covered":
        return component
    if mode == "fallback_empty":
        return component if not old and component else old
    if mode == "fallback_nonempty":
        return component if component else old
    if mode == "union":
        return dedupe(old + component, numeric)
    if mode == "intersection":
        component_keys = {value_key(value, numeric) for value in component}
        return [value for value in old if value_key(value, numeric) in component_keys]
    raise ValueError(mode)


def apply_component(
    baseline_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
    relation: str,
    mode: str,
) -> tuple[list[dict[str, Any]], int]:
    numeric = relation in NUMERIC_RELATIONS
    component_by_key = {row_key(row): canonical_objects(row) for row in component_rows}
    candidate = deepcopy(baseline_rows)
    changed = 0
    for row in candidate:
        if row.get("Relation") != relation:
            continue
        old = canonical_objects(row)
        component = component_by_key.get(row_key(row), [])
        new = merge_values(old, component, mode, numeric)
        if new != old:
            row["ObjectEntities"] = new
            changed += 1
    return candidate, changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relation", required=True)
    parser.add_argument("--train-components", nargs="+", type=Path, required=True)
    parser.add_argument("--val-components", nargs="+", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=["fallback_empty", "union", "fallback_nonempty", "replace_covered", "intersection"])
    args = parser.parse_args()

    if len(args.train_components) != len(args.val_components):
        raise SystemExit("--train-components and --val-components must have the same length")

    relation = args.relation
    numeric = relation in NUMERIC_RELATIONS
    train_gold_rows = [row for row in read_jsonl(args.train_gold) if row.get("Relation") == relation]
    val_gold_rows = read_jsonl(args.val_gold)
    baseline_rows = read_jsonl(args.baseline)
    train_sources = [load_relation(path, relation) for path in args.train_components]
    val_sources = [load_relation(path, relation) for path in args.val_components]

    baseline_summary = evaluate_predictions(baseline_rows, val_gold_rows)
    precision_gate = baseline_summary[relation]["macro-p"]
    train_sweeps = []
    selected = None
    max_votes = len(train_sources)
    for min_votes in range(1, max_votes + 1):
        component = build_vote_component(train_gold_rows, train_sources, relation, min_votes)
        summary = evaluate_matching_predictions(component, train_gold_rows)
        rel = summary[relation]
        nonempty = sum(1 for row in component if canonical_objects(row))
        item = {
            "min_source_votes": min_votes,
            "nonempty_rows": nonempty,
            "relation_f1": rel["macro-f1"],
            "relation_p": rel["macro-p"],
            "relation_r": rel["macro-r"],
        }
        train_sweeps.append(item)
        if nonempty and rel["macro-p"] >= precision_gate:
            if selected is None or (rel["macro-f1"], rel["macro-p"], rel["macro-r"]) > (
                selected["relation_f1"],
                selected["relation_p"],
                selected["relation_r"],
            ):
                selected = item

    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_runs = []
    selected_component_path = None
    if selected is not None:
        component = build_vote_component(
            [row for row in val_gold_rows if row.get("Relation") == relation],
            val_sources,
            relation,
            selected["min_source_votes"],
        )
        selected_component_path = args.output_dir / f"{relation}_vote_min{selected['min_source_votes']}_component.jsonl"
        write_jsonl(selected_component_path, component)
        for mode in args.modes:
            candidate, changed = apply_component(baseline_rows, component, relation, mode)
            candidate_path = args.output_dir / f"{relation}_vote_min{selected['min_source_votes']}_{mode}.jsonl"
            summary_path = args.output_dir / f"{relation}_vote_min{selected['min_source_votes']}_{mode}.summary.json"
            write_jsonl(candidate_path, candidate)
            summary = evaluate_predictions(candidate, val_gold_rows)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            val_runs.append(
                {
                    "mode": mode,
                    "changed_rows": changed,
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "relation_f1": summary[relation]["macro-f1"],
                    "relation_p": summary[relation]["macro-p"],
                    "relation_r": summary[relation]["macro-r"],
                    "candidate": str(candidate_path),
                    "candidate_sha256": sha256(candidate_path),
                    "summary": str(summary_path),
                    "summary_sha256": sha256(summary_path),
                }
            )
        val_runs.sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)

    report = {
        "relation": relation,
        "numeric": numeric,
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation": baseline_summary[relation],
        "precision_gate": precision_gate,
        "selection_rule": "Choose the non-empty train vote threshold with precision >= current validation-baseline relation precision and highest train F1; apply that fixed threshold to validation.",
        "train_components": [{"path": str(path), "sha256": sha256(path)} for path in args.train_components],
        "val_components": [{"path": str(path), "sha256": sha256(path)} for path in args.val_components],
        "train_sweeps": train_sweeps,
        "selected": selected,
        "selected_val_component": str(selected_component_path) if selected_component_path else None,
        "selected_val_component_sha256": sha256(selected_component_path) if selected_component_path else None,
        "validation_runs": val_runs,
        "decision_hint": "reject/no promotion" if not val_runs or val_runs[0]["macro_f1"] <= baseline_summary["*** All Relations ***"]["macro-f1"] else "inspect before promotion",
    }
    report_path = args.output_dir / f"{relation}_train_gated_vote_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "selected": selected, "top_validation": val_runs[:3]}, indent=2))


if __name__ == "__main__":
    main()
