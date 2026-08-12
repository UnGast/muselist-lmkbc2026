#!/usr/bin/env python3
"""Inventory saved standalone model-scout summaries and reports.

This is an experiment-planning aid, not a candidate selector. It scans saved
balanced/train scout artifacts and ranks standalone models by the scores already
recorded in their report or summary JSON files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


RELATIONS = [
    "awardWonBy",
    "companyTradesAtStockExchange",
    "countryLandBordersCountry",
    "hasArea",
    "hasCapacity",
    "personHasCityOfDeath",
]
HIGH_HEADROOM = ["hasArea", "hasCapacity", "personHasCityOfDeath"]


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def score_from_summary(data: dict[str, Any]) -> tuple[float | None, dict[str, float]]:
    all_rel = data.get("*** All Relations ***")
    if not isinstance(all_rel, dict):
        return None, {}
    macro = all_rel.get("macro-f1")
    if not isinstance(macro, (int, float)):
        return None, {}
    relations = {}
    for relation in RELATIONS:
        values = data.get(relation)
        if isinstance(values, dict) and isinstance(values.get("macro-f1"), (int, float)):
            relations[relation] = float(values["macro-f1"])
    return float(macro), relations


def score_from_report(data: dict[str, Any]) -> tuple[float | None, dict[str, float]]:
    macro = data.get("candidate_macro_f1")
    rels = data.get("candidate_relation_f1")
    if isinstance(macro, (int, float)) and isinstance(rels, dict):
        return float(macro), {
            relation: float(value)
            for relation, value in rels.items()
            if relation in RELATIONS and isinstance(value, (int, float))
        }
    return score_from_summary(data)


def infer_scope(path: Path) -> str:
    text = str(path).lower()
    if "train60" in text or "_train_" in text:
        return "train"
    if "balanced60" in text:
        return "balanced_validation"
    return "unknown"


def infer_model_label(path: Path, data: dict[str, Any]) -> str:
    model = data.get("model")
    if isinstance(model, str) and model:
        return model
    parts = path.parts
    for part in parts:
        if part.startswith(("openrouter_", "scads_")) and "model_catalog" not in part:
            return part
    return path.parent.name


def collect(paths: list[Path]) -> list[dict[str, Any]]:
    items = []
    seen: set[tuple[str, str, str]] = set()
    for path in paths:
        data = read_json(path)
        if not data:
            continue
        macro, relations = score_from_report(data)
        if macro is None or not relations:
            continue
        complete_relation_set = all(relation in relations for relation in RELATIONS)
        label = infer_model_label(path, data)
        scope = infer_scope(path)
        key = (label, scope, str(path))
        if key in seen:
            continue
        seen.add(key)
        high_values = [relations.get(relation, 0.0) for relation in HIGH_HEADROOM]
        items.append(
            {
                "label": label,
                "scope": scope,
                "macro_f1": macro,
                "high_headroom_mean": sum(high_values) / len(high_values),
                "complete_relation_set": complete_relation_set,
                "relations": {relation: relations.get(relation, 0.0) for relation in RELATIONS},
                "path": str(path),
            }
        )
    return sorted(items, key=lambda item: (item["macro_f1"], item["high_headroom_mean"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs/api_smoke"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=40)
    parser.add_argument("--include-incomplete", action="store_true")
    args = parser.parse_args()

    paths = sorted(args.runs.glob("**/*report.json")) + sorted(args.runs.glob("**/summary.json"))
    items = collect(paths)
    complete = [item for item in items if item["complete_relation_set"]]
    incomplete = [item for item in items if not item["complete_relation_set"]]
    report = {
        "runs": str(args.runs),
        "scanned_json_files": len(paths),
        "scored_items": len(items),
        "complete_items": len(complete),
        "incomplete_items": len(incomplete),
        "top_complete_by_macro_f1": complete[: args.top_n],
        "top_complete_by_high_headroom": sorted(
            complete,
            key=lambda item: (item["high_headroom_mean"], item["macro_f1"]),
            reverse=True,
        )[: args.top_n],
        "top_incomplete_by_macro_f1": incomplete[: args.top_n],
        "top_by_high_headroom": sorted(
            items,
            key=lambda item: (item["high_headroom_mean"], item["macro_f1"]),
            reverse=True,
        )[: args.top_n],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("label\tscope\tmacro_f1\thigh_headroom\tarea\tcapacity\tdeath\tpath")
    printed = items if args.include_incomplete else complete
    for item in printed[: args.top_n]:
        rel = item["relations"]
        print(
            f"{item['label']}\t{item['scope']}\t{item['macro_f1']:.10f}\t"
            f"{item['high_headroom_mean']:.10f}\t{rel['hasArea']:.10f}\t"
            f"{rel['hasCapacity']:.10f}\t{rel['personHasCityOfDeath']:.10f}\t{item['path']}"
        )


if __name__ == "__main__":
    main()
