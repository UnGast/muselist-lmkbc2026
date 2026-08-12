#!/usr/bin/env python3
"""Train-gated weighted voting over paired numeric component predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_match(pred: str, gold_values: list[str], tolerance: float) -> bool:
    pred_value = parse_float(pred)
    if pred_value is None:
        return False
    for gold in gold_values:
        gold_value = parse_float(gold)
        if gold_value is None:
            continue
        if gold_value == 0:
            if abs(pred_value) <= tolerance:
                return True
        elif abs(pred_value - gold_value) / abs(gold_value) <= tolerance:
            return True
    return False


def close(a: float, b: float, tolerance: float) -> bool:
    if a == b:
        return True
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) / scale <= tolerance


def load_relation(path: Path, relation: str) -> dict[tuple[str, str], list[str]]:
    return {
        row_key(row): canonical_objects(row)
        for row in read_jsonl(path)
        if row.get("Relation") == relation
    }


def source_weight(source: dict[tuple[str, str], list[str]], gold_by_key: dict[tuple[str, str], list[str]], tolerance: float) -> dict[str, Any]:
    pred = 0
    tp = 0
    rows = 0
    for key, values in source.items():
        if not values:
            continue
        rows += 1
        gold_values = gold_by_key.get(key, [])
        for value in values:
            if parse_float(value) is None:
                continue
            pred += 1
            if numeric_match(value, gold_values, tolerance):
                tp += 1
    precision = tp / pred if pred else 0.0
    return {"rows": rows, "pred": pred, "tp": tp, "precision": precision}


def best_cluster(values: list[tuple[str, float, float, str]], tolerance: float) -> tuple[list[str], float, int, list[str]]:
    clusters: list[dict[str, Any]] = []
    for display, parsed, weight, source in values:
        target = None
        for cluster in clusters:
            if close(parsed, cluster["center"], tolerance):
                target = cluster
                break
        if target is None:
            target = {"center": parsed, "values": [], "score": 0.0, "sources": set()}
            clusters.append(target)
        target["values"].append(display)
        target["score"] += weight
        target["sources"].add(source)
    if not clusters:
        return [], 0.0, 0, []
    clusters.sort(key=lambda c: (c["score"], len(c["sources"])), reverse=True)
    top = clusters[0]
    return [top["values"][0]], float(top["score"]), len(top["sources"]), sorted(top["sources"])


def build_component(
    template_rows: list[dict[str, Any]],
    sources: list[tuple[str, dict[tuple[str, str], list[str]]]],
    weights: dict[str, float],
    relation: str,
    tolerance: float,
    min_weight: float,
    min_sources: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    diagnostics = []
    for row in template_rows:
        if row.get("Relation") != relation:
            continue
        key = row_key(row)
        candidates: list[tuple[str, float, float, str]] = []
        for name, source in sources:
            seen_values = set()
            for value in source.get(key, []):
                parsed = parse_float(value)
                if parsed is None:
                    continue
                value_key = f"{parsed:.8g}"
                if value_key in seen_values:
                    continue
                seen_values.add(value_key)
                candidates.append((value, parsed, weights.get(name, 0.0), name))
        objects, score, source_count, used_sources = best_cluster(candidates, tolerance)
        if score < min_weight or source_count < min_sources:
            objects = []
        rows.append({"SubjectEntity": row["SubjectEntity"], "Relation": relation, "ObjectEntities": objects})
        diagnostics.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": relation,
                "ObjectEntities": objects,
                "cluster_score": score,
                "cluster_sources": source_count,
                "sources": used_sources,
            }
        )
    return rows, diagnostics


def dedupe_numeric(values: list[str]) -> list[str]:
    seen = set()
    out = []
    for value in values:
        parsed = parse_float(value)
        if parsed is None:
            continue
        key = f"{parsed:.8g}"
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def merge_values(old: list[str], component: list[str], mode: str) -> list[str]:
    if mode == "replace_covered":
        return component
    if mode == "fallback_empty":
        return component if not old and component else old
    if mode == "fallback_nonempty":
        return component if component else old
    if mode == "union":
        return dedupe_numeric(old + component)
    if mode == "intersection":
        comp = {f"{parsed:.8g}" for value in component if (parsed := parse_float(value)) is not None}
        return [value for value in old if (parsed := parse_float(value)) is not None and f"{parsed:.8g}" in comp]
    raise ValueError(mode)


def apply_component(baseline_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]], relation: str, mode: str) -> tuple[list[dict[str, Any]], int]:
    component_by_key = {row_key(row): canonical_objects(row) for row in component_rows}
    candidate = deepcopy(baseline_rows)
    changed = 0
    for row in candidate:
        if row.get("Relation") != relation:
            continue
        old = canonical_objects(row)
        new = merge_values(old, component_by_key.get(row_key(row), []), mode)
        if new != old:
            row["ObjectEntities"] = new
            changed += 1
    return candidate, changed


def parse_named_path(value: str) -> tuple[str, Path]:
    name, path = value.split("=", 1)
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--train-component", action="append", type=parse_named_path, required=True)
    parser.add_argument("--val-component", action="append", type=parse_named_path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--min-weight", default="0.2,0.4,0.6,0.8,1.0,1.2,1.5,2.0")
    parser.add_argument("--min-sources", default="1,2,3,4")
    parser.add_argument("--modes", nargs="+", default=["fallback_empty", "union", "fallback_nonempty", "replace_covered", "intersection"])
    args = parser.parse_args()

    train_paths = dict(args.train_component)
    val_paths = dict(args.val_component)
    if set(train_paths) != set(val_paths):
        raise SystemExit("train and validation component names must match")

    train_gold = [row for row in read_jsonl(args.train_gold) if row.get("Relation") == args.relation]
    val_gold = read_jsonl(args.val_gold)
    baseline_rows = read_jsonl(args.baseline)
    baseline_summary = evaluate_predictions(baseline_rows, val_gold)
    precision_gate = baseline_summary[args.relation]["macro-p"]
    gold_by_key = {row_key(row): canonical_objects(row) for row in train_gold}

    train_sources = [(name, load_relation(path, args.relation)) for name, path in train_paths.items()]
    val_sources = [(name, load_relation(path, args.relation)) for name, path in val_paths.items()]
    source_stats = {name: source_weight(source, gold_by_key, args.tolerance) for name, source in train_sources}
    weights = {name: stats["precision"] for name, stats in source_stats.items()}

    train_trials = []
    for min_weight in [float(x) for x in args.min_weight.split(",") if x]:
        for min_sources in [int(x) for x in args.min_sources.split(",") if x]:
            component, _ = build_component(train_gold, train_sources, weights, args.relation, args.tolerance, min_weight, min_sources)
            summary = evaluate_matching_predictions(component, train_gold)
            rel = summary[args.relation]
            train_trials.append(
                {
                    "min_weight": min_weight,
                    "min_sources": min_sources,
                    "nonempty_rows": sum(1 for row in component if canonical_objects(row)),
                    "relation_f1": rel["macro-f1"],
                    "relation_p": rel["macro-p"],
                    "relation_r": rel["macro-r"],
                }
            )
    eligible = [row for row in train_trials if row["nonempty_rows"] and row["relation_p"] >= precision_gate]
    selected = max(eligible, key=lambda r: (r["relation_f1"], r["relation_p"], r["relation_r"], r["nonempty_rows"]), default=None)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_runs = []
    component_path = None
    diagnostic_path = None
    if selected:
        component, diagnostics = build_component(
            [row for row in val_gold if row.get("Relation") == args.relation],
            val_sources,
            weights,
            args.relation,
            args.tolerance,
            selected["min_weight"],
            selected["min_sources"],
        )
        component_path = args.output_dir / f"{args.relation}_weighted_component.jsonl"
        diagnostic_path = args.output_dir / f"{args.relation}_weighted_component_diagnostics.jsonl"
        write_jsonl(component_path, component)
        write_jsonl(diagnostic_path, diagnostics)
        for mode in args.modes:
            candidate, changed = apply_component(baseline_rows, component, args.relation, mode)
            candidate_path = args.output_dir / f"{args.relation}_weighted_{mode}.jsonl"
            summary_path = args.output_dir / f"{args.relation}_weighted_{mode}.summary.json"
            write_jsonl(candidate_path, candidate)
            summary = evaluate_predictions(candidate, val_gold)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            val_runs.append(
                {
                    "mode": mode,
                    "changed_rows": changed,
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "relation_f1": summary[args.relation]["macro-f1"],
                    "relation_p": summary[args.relation]["macro-p"],
                    "relation_r": summary[args.relation]["macro-r"],
                    "candidate": str(candidate_path),
                    "candidate_sha256": sha256(candidate_path),
                    "summary": str(summary_path),
                    "summary_sha256": sha256(summary_path),
                }
            )
        val_runs.sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)

    report = {
        "relation": args.relation,
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation": baseline_summary[args.relation],
        "precision_gate": precision_gate,
        "tolerance": args.tolerance,
        "source_stats": source_stats,
        "weights": weights,
        "train_components": [{"name": name, "path": str(path), "sha256": sha256(path)} for name, path in train_paths.items()],
        "val_components": [{"name": name, "path": str(path), "sha256": sha256(path)} for name, path in val_paths.items()],
        "train_trials": train_trials,
        "selected": selected,
        "component": str(component_path) if component_path else None,
        "component_sha256": sha256(component_path) if component_path else None,
        "diagnostics": str(diagnostic_path) if diagnostic_path else None,
        "diagnostics_sha256": sha256(diagnostic_path) if diagnostic_path else None,
        "validation_runs": val_runs,
        "decision_hint": "reject/no promotion" if not val_runs or val_runs[0]["macro_f1"] <= baseline_summary["*** All Relations ***"]["macro-f1"] else "inspect before promotion",
    }
    report_path = args.output_dir / f"{args.relation}_weighted_numeric_vote_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "selected": selected, "top_validation": val_runs[:3]}, indent=2))


if __name__ == "__main__":
    main()
