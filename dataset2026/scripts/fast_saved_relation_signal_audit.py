#!/usr/bin/env python3
"""Fast relation-level audit of saved full-validation prediction artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import normalize_string, parse_float, read_jsonl


RELATION_COUNTS = {
    "awardWonBy": 10,
    "companyTradesAtStockExchange": 100,
    "countryLandBordersCountry": 68,
    "hasArea": 100,
    "hasCapacity": 100,
    "personHasCityOfDeath": 100,
}

EXCLUDE_MARKERS = [
    ".responses.",
    ".pack.",
    "row_oracle",
    "non_candidate",
    "nonpackageable",
    "oracle_non_candidate",
    "diagnostic_combos",
    "hard_scout",
    "death_hard",
    "area_hard",
    "stock_hard",
    "zero_f1",
    "current_validation",
    "validation_selected",
    "latest_crossfit_weak_relations/",
    "latest_crossfit_weak_relations_clean2",
    "numeric_crossfit_selection_clean",
    "numeric_crossfit_selection/",
    "crossfit_candidate_selection.jsonl",
    "capacity_award_relation_crossfit_clean",
    "exactprune",
    "exact_prune",
    "contaminated",
    "with_gold",
    "error_rows",
    "prompt_priority",
    "raw.jsonl",
    "source_rows",
    "val_balanced_smoke",
    "balanced60",
    "train.jsonl",
    "test.jsonl",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reason_to_skip(path: Path) -> str:
    text = str(path).lower()
    for marker in EXCLUDE_MARKERS:
        if marker.lower() in text:
            return f"excluded marker {marker}"
    if path.name.endswith((".summary.json", ".report.json")):
        return "not predictions jsonl"
    return ""


def shape_ok(rows: list[dict[str, Any]]) -> bool:
    counts = {relation: 0 for relation in RELATION_COUNTS}
    for row in rows:
        relation = row.get("Relation")
        if relation not in counts:
            return False
        if not isinstance(row.get("SubjectEntity"), str):
            return False
        if not isinstance(row.get("ObjectEntities"), list):
            return False
        counts[relation] += 1
    return counts == RELATION_COUNTS


def subject_relation_key(row: dict[str, Any]) -> tuple[str, str]:
    return (row["SubjectEntity"], row["Relation"])


def flatten_predictions(objects: Any) -> list[str]:
    out = []
    seen = set()
    if not isinstance(objects, list):
        return []
    for value in objects:
        if isinstance(value, list):
            if not value:
                continue
            value = value[0]
        if not isinstance(value, str):
            continue
        key = normalize_string(value)
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def build_gold_cache(gold_rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    cache = {}
    for row in gold_rows:
        relation = row["Relation"]
        gold_items = row.get("ObjectEntities", [])
        if gold_items and isinstance(gold_items[0], str):
            gold_items = [[value] for value in gold_items]
        if relation in {"hasArea", "hasCapacity"}:
            cache[subject_relation_key(row)] = {
                "relation": relation,
                "numeric": [parse_float(item[0]) for item in gold_items if item],
            }
        else:
            cache[subject_relation_key(row)] = {
                "relation": relation,
                "aliases": [
                    {normalize_string(alias) for alias in item if isinstance(alias, str)}
                    for item in gold_items
                ],
            }
    return cache


def string_tp(preds: list[str], alias_sets: list[set[str]]) -> int:
    pred_keys = list({normalize_string(pred) for pred in preds})
    adj = [
        {index for index, aliases in enumerate(alias_sets) if pred_key in aliases}
        for pred_key in pred_keys
    ]
    matched: dict[int, int] = {}

    def augment(pred_index: int, visited: set[int]) -> bool:
        for gold_index in adj[pred_index]:
            if gold_index in visited:
                continue
            visited.add(gold_index)
            if gold_index not in matched or augment(matched[gold_index], visited):
                matched[gold_index] = pred_index
                return True
        return False

    for pred_index in range(len(pred_keys)):
        augment(pred_index, set())
    return len(matched)


def numeric_tp(preds: list[str], gold_nums: list[float | None], tolerance: float = 0.05) -> int:
    matched: set[int] = set()
    tp = 0
    for pred in preds:
        pred_num = parse_float(pred)
        if pred_num is None:
            continue
        for index, gold_num in enumerate(gold_nums):
            if index in matched or gold_num in {None, 0}:
                continue
            if abs(pred_num - gold_num) / gold_num <= tolerance:
                matched.add(index)
                tp += 1
                break
    return tp


def row_f1(preds: list[str], gold_info: dict[str, Any]) -> float:
    if gold_info["relation"] in {"hasArea", "hasCapacity"}:
        total_gt = len(gold_info["numeric"])
        tp = numeric_tp(preds, gold_info["numeric"])
    else:
        total_gt = len(gold_info["aliases"])
        tp = string_tp(preds, gold_info["aliases"])
    precision = tp / len(preds) if preds else 1.0
    recall = tp / total_gt if total_gt else 1.0
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def evaluate_relation_f1(
    pred_rows: list[dict[str, Any]],
    gold_cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, float]:
    totals: dict[str, list[float]] = {relation: [] for relation in RELATION_COUNTS}
    pred_by_key = {subject_relation_key(row): row for row in pred_rows}
    for key, gold_info in gold_cache.items():
        row = pred_by_key.get(key)
        preds = flatten_predictions(row.get("ObjectEntities", []) if row else [])
        totals[gold_info["relation"]].append(row_f1(preds, gold_info))
    return {relation: sum(values) / len(values) for relation, values in totals.items()}


def changed_rows_by_relation(
    rows: list[dict[str, Any]],
    baseline_by_key: dict[tuple[str, str], list[Any]],
) -> dict[str, int]:
    changed = {relation: 0 for relation in RELATION_COUNTS}
    for row in rows:
        key = subject_relation_key(row)
        if row.get("ObjectEntities") != baseline_by_key.get(key):
            changed[row["Relation"]] += 1
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs/api_smoke"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    gold_rows = read_jsonl(args.gold)
    gold_cache = build_gold_cache(gold_rows)
    baseline_rows = read_jsonl(args.baseline)
    baseline_f1 = evaluate_relation_f1(baseline_rows, gold_cache)
    baseline_by_key = {
        subject_relation_key(row): row.get("ObjectEntities", [])
        for row in baseline_rows
    }
    baseline_macro = sum(
        baseline_f1[relation] * count for relation, count in RELATION_COUNTS.items()
    ) / sum(RELATION_COUNTS.values())

    relation_hits: dict[str, list[dict[str, Any]]] = {relation: [] for relation in RELATION_COUNTS}
    macro_hits: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    scanned_count = 0

    for path in sorted(args.runs.glob("**/*.jsonl")):
        skip = reason_to_skip(path)
        if skip:
            skipped.append({"path": str(path), "reason": skip})
            continue
        try:
            rows = read_jsonl(path)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"path": str(path), "reason": repr(exc)})
            continue
        if not shape_ok(rows):
            skipped.append({"path": str(path), "reason": f"shape mismatch rows={len(rows)}"})
            continue

        scanned_count += 1
        relation_f1 = evaluate_relation_f1(rows, gold_cache)
        macro_f1 = sum(
            relation_f1[relation] * count for relation, count in RELATION_COUNTS.items()
        ) / sum(RELATION_COUNTS.values())
        changed = changed_rows_by_relation(rows, baseline_by_key)
        item = {
            "path": str(path),
            "sha256": sha256(path),
            "macro_f1": macro_f1,
            "delta_macro_f1": macro_f1 - baseline_macro,
            "relations": {
                relation: {
                    "f1": relation_f1[relation],
                    "delta": relation_f1[relation] - baseline_f1[relation],
                    "changed_rows": changed[relation],
                }
                for relation in RELATION_COUNTS
            },
        }
        macro_hits.append(item)
        for relation in RELATION_COUNTS:
            if item["relations"][relation]["delta"] > 0:
                relation_hits[relation].append(item)

    macro_hits.sort(key=lambda row: row["macro_f1"], reverse=True)
    for relation, hits in relation_hits.items():
        hits.sort(key=lambda row: row["relations"][relation]["f1"], reverse=True)

    report = {
        "goal": "find saved full-validation relation-level signal under strict path exclusions",
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_macro,
        "baseline_relation_f1": baseline_f1,
        "gold": str(args.gold),
        "runs": str(args.runs),
        "exclude_markers": EXCLUDE_MARKERS,
        "scanned_count": scanned_count,
        "skipped_count": len(skipped),
        "top_macro": macro_hits[: args.top_n],
        "above_baseline_macro": [row for row in macro_hits if row["macro_f1"] > baseline_macro],
        "top_by_relation": {
            relation: hits[: args.top_n] for relation, hits in relation_hits.items()
        },
        "skipped_sample": skipped[:200],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "baseline_macro_f1": baseline_macro,
                "scanned_count": scanned_count,
                "above_baseline_macro_count": len(report["above_baseline_macro"]),
                "top_macro": [
                    {
                        "macro_f1": row["macro_f1"],
                        "delta": row["delta_macro_f1"],
                        "path": row["path"],
                    }
                    for row in report["top_macro"][:5]
                ],
                "positive_relation_counts": {
                    relation: len(hits) for relation, hits in relation_hits.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
