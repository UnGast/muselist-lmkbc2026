#!/usr/bin/env python3
"""Train-gated component merge by coarse subject category.

This is a label-free validation diagnostic: released-train labels select
component/category pairs, then the fixed choices are applied to validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_equalish(pred: str, gold_values: list[str], tolerance: float = 0.05) -> bool:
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


def subject_categories(subject: str) -> set[str]:
    text = subject.lower()
    tokens = set(re.findall(r"[a-z0-9]+", text))
    categories = {"all"}
    if len(tokens) == 1:
        categories.add("single_token")
    if len(tokens) >= 4:
        categories.add("long_name")

    keyword_groups = {
        "stadium": {"stadium", "stadion", "stadio", "estadio"},
        "arena": {"arena", "dome", "coliseum", "coliseo"},
        "park_field": {"park", "field", "ground", "grounds", "oval"},
        "hall_center": {"hall", "centre", "center", "zentrum"},
        "theatre": {"theatre", "theater", "opera", "auditorium"},
        "station_terminal": {"station", "terminal"},
        "airport": {"airport", "airfield"},
        "bridge": {"bridge"},
        "island": {"island", "isle", "isla", "ilha", "ile", "otok"},
        "lake": {"lake", "loch", "lough", "meer", "see"},
        "river": {"river", "creek", "stream"},
        "mountain": {"mount", "mountain", "peak", "volcano"},
        "saint_place": {"saint", "st"},
    }
    for category, words in keyword_groups.items():
        if tokens & words:
            categories.add(category)
    return categories


def relation_match(pred: str, gold_values: list[str], relation: str) -> bool:
    if relation in {"hasArea", "hasCapacity"}:
        return numeric_equalish(pred, gold_values)
    pred_norm = pred.casefold().strip()
    return any(pred_norm == gold.casefold().strip() for gold in gold_values)


def dedupe(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.casefold().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def choose(old: list[str], component: list[str], mode: str) -> list[str]:
    if mode == "replace_covered":
        return component
    if mode == "fallback_empty":
        return component if not old and component else old
    if mode == "fallback_nonempty":
        return component if component else old
    if mode == "union":
        return dedupe(old + component)
    raise ValueError(mode)


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "SubjectEntity",
        "Relation",
        "source",
        "category",
        "mode",
        "old_count",
        "component_count",
        "new_count",
        "old",
        "component",
        "new",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def parse_component(value: str) -> tuple[str, Path]:
    name, path = value.split("=", 1)
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-component", action="append", type=parse_component, required=True)
    parser.add_argument("--val-component", action="append", type=parse_component, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-support", default="2,3,5,8")
    parser.add_argument("--precision-gate", default="0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--mode", action="append", default=["fallback_empty", "fallback_nonempty", "replace_covered", "union"])
    args = parser.parse_args()

    train_components = dict(args.train_component)
    val_components = dict(args.val_component)
    if set(train_components) != set(val_components):
        raise SystemExit("train and validation component names must match")

    train_gold = [row for row in read_jsonl(args.train_gold) if row["Relation"] == args.relation]
    val_gold = read_jsonl(args.val_gold)
    baseline = read_jsonl(args.baseline)
    gold_by_key = {row_key(row): canonical_objects(row) for row in train_gold}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[tuple[str, str], dict[str, int]] = {}
    train_rows_by_source: dict[str, list[dict[str, Any]]] = {}
    val_rows_by_source: dict[str, list[dict[str, Any]]] = {}
    for name, path in train_components.items():
        rows = [row for row in read_jsonl(path) if row["Relation"] == args.relation]
        train_rows_by_source[name] = rows
        for row in rows:
            values = canonical_objects(row)
            if not values:
                continue
            gold_values = gold_by_key.get(row_key(row), [])
            for category in subject_categories(row["SubjectEntity"]):
                item = stats.setdefault((name, category), {"rows": 0, "pred": 0, "tp": 0})
                item["rows"] += 1
                item["pred"] += len(values)
                item["tp"] += sum(1 for value in values if relation_match(value, gold_values, args.relation))
    for name, path in val_components.items():
        val_rows_by_source[name] = [row for row in read_jsonl(path) if row["Relation"] == args.relation]

    trials: list[dict[str, Any]] = []
    for min_support in [int(x) for x in args.min_support.split(",") if x]:
        for precision_gate in [float(x) for x in args.precision_gate.split(",") if x]:
            selected = {
                key
                for key, item in stats.items()
                if item["pred"] >= min_support and item["tp"] / item["pred"] >= precision_gate
            }
            train_pred: list[dict[str, Any]] = []
            for gold_row in train_gold:
                subject = gold_row["SubjectEntity"]
                cats = subject_categories(subject)
                values: list[str] = []
                for source, rows in train_rows_by_source.items():
                    source_by_key = {row_key(row): row for row in rows}
                    row = source_by_key.get(row_key(gold_row))
                    if row and any((source, category) in selected for category in cats):
                        values.extend(canonical_objects(row))
                train_pred.append({"SubjectEntity": subject, "Relation": args.relation, "ObjectEntities": dedupe(values)})
            summary = evaluate_matching_predictions(train_pred, train_gold)
            trials.append(
                {
                    "min_support": min_support,
                    "precision_gate": precision_gate,
                    "selected_count": len(selected),
                    "train_f1": summary[args.relation]["macro-f1"],
                    "train_p": summary[args.relation]["macro-p"],
                    "train_r": summary[args.relation]["macro-r"],
                    "selected": sorted([{"source": source, "category": category, **stats[(source, category)]} for source, category in selected], key=lambda x: (x["source"], x["category"])),
                }
            )
    trials.sort(key=lambda row: (row["train_f1"], row["train_p"], row["train_r"], row["selected_count"]), reverse=True)
    best = trials[0] if trials else {"selected": []}
    selected = {(item["source"], item["category"]) for item in best.get("selected", [])}

    val_by_source_key = {
        source: {row_key(row): canonical_objects(row) for row in rows}
        for source, rows in val_rows_by_source.items()
    }
    candidates = []
    for mode in args.mode:
        rows = deepcopy(baseline)
        changes: list[dict[str, Any]] = []
        for row in rows:
            if row["Relation"] != args.relation:
                continue
            cats = subject_categories(row["SubjectEntity"])
            component_values: list[str] = []
            used: list[str] = []
            for source, by_key in val_by_source_key.items():
                if any((source, category) in selected for category in cats):
                    values = by_key.get(row_key(row), [])
                    if values:
                        component_values.extend(values)
                        used.append(source)
            old = canonical_objects(row)
            component = dedupe(component_values)
            new = choose(old, component, mode)
            if new == old:
                continue
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": args.relation,
                    "source": ",".join(sorted(set(used))),
                    "category": ",".join(sorted(cats)),
                    "mode": mode,
                    "old_count": len(old),
                    "component_count": len(component),
                    "new_count": len(new),
                    "old": "|".join(old),
                    "component": "|".join(component),
                    "new": "|".join(new),
                }
            )
        out = args.output_dir / f"{args.relation}_{mode}.jsonl"
        summary_path = args.output_dir / f"{args.relation}_{mode}.summary.json"
        changes_path = args.output_dir / f"{args.relation}_{mode}.changes.tsv"
        write_jsonl(out, rows)
        summary = evaluate_predictions(rows, val_gold)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        write_tsv(changes_path, changes)
        candidates.append(
            {
                "mode": mode,
                "changed_rows": len(changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "relation_f1": summary[args.relation]["macro-f1"],
                "relation_p": summary[args.relation]["macro-p"],
                "relation_r": summary[args.relation]["macro-r"],
                "prediction": str(out),
                "sha256": {"prediction": sha256(out), "summary": sha256(summary_path), "changes": sha256(changes_path)},
            }
        )

    report = {
        "relation": args.relation,
        "baseline": str(args.baseline),
        "train_components": {name: str(path) for name, path in train_components.items()},
        "val_components": {name: str(path) for name, path in val_components.items()},
        "best_train_policy": best,
        "all_train_trials": trials,
        "validation_candidates": sorted(candidates, key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True),
    }
    report_path = args.output_dir / "subject_category_component_filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "sha256": sha256(report_path), "best_train": best, "validation": report["validation_candidates"][:4]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
