#!/usr/bin/env python3
"""Train-calibrate capacity confidence responses and transfer to validation."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, prediction_row, read_jsonl, write_jsonl


CONF_ORDER = {"low": 1, "medium": 2, "high": 3}
NUMERIC_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def clean_json_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text, flags=re.I).strip()
    text = re.sub(r"```$", "", text, flags=re.I).strip()
    return text


def parse_confidence_items(text: str) -> list[tuple[str, str]]:
    text = clean_json_text(text)
    items: list[tuple[str, str]] = []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        values = parsed.get("ObjectEntities", [])
        if isinstance(values, list):
            for item in values:
                if isinstance(item, dict):
                    value = item.get("value") or item.get("Value") or item.get("capacity")
                    confidence = str(item.get("confidence") or item.get("Confidence") or "low").lower().strip()
                    if value is not None and parse_float(value) is not None:
                        items.append((str(value).replace(",", "").strip(), confidence if confidence in CONF_ORDER else "low"))
                elif parse_float(item) is not None:
                    items.append((str(item).replace(",", "").strip(), "low"))
    if not items:
        for match in NUMERIC_PATTERN.finditer(text):
            value = match.group(0).replace(",", "")
            if parse_float(value) is not None:
                items.append((value, "low"))
    return items[:2]


def predictions_from_responses(
    responses: Path,
    *,
    gold_rows: list[dict[str, Any]],
    min_confidence: str,
    min_count: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, str], list[tuple[str, str]]] = defaultdict(list)
    meta: dict[tuple[int, str, str], dict[str, str]] = {}
    for row in read_jsonl(responses):
        if row.get("Relation") != "hasCapacity":
            continue
        key = (int(row.get("row_index", 0)), row["SubjectEntity"], row["Relation"])
        grouped[key].extend(parse_confidence_items(raw_content(row)))
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}
    seen = {(subject, relation) for _, subject, relation in grouped}
    for row in gold_rows:
        if row.get("Relation") == "hasCapacity" and row_key(row) not in seen:
            grouped[(len(grouped) + 1, row["SubjectEntity"], row["Relation"])] = []
            meta[(len(grouped), row["SubjectEntity"], row["Relation"])] = {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
            }

    threshold = CONF_ORDER[min_confidence]
    predictions = []
    for key in sorted(grouped):
        counts: Counter[str] = Counter()
        surfaces: dict[str, str] = {}
        for value, confidence in grouped[key]:
            if CONF_ORDER.get(confidence, 0) < threshold:
                continue
            parsed = parse_float(value)
            if parsed is None:
                continue
            value_key = f"{parsed:.8g}"
            counts[value_key] += 1
            surfaces.setdefault(value_key, value)
        objects = [surfaces[value_key] for value_key, count in counts.items() if count >= min_count]
        predictions.append(prediction_row(meta[key], objects[:2]))
    return predictions


def splice_relation(baseline_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {row_key(row): row for row in component_rows}
    out = []
    for row in baseline_rows:
        if row.get("Relation") == "hasCapacity":
            out.append(copy.deepcopy(by_key[row_key(row)]))
        else:
            out.append(copy.deepcopy(row))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-responses", type=Path, required=True)
    parser.add_argument("--val-responses", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    train_gold = read_jsonl(args.train_gold)
    val_gold = read_jsonl(args.val_gold)
    baseline_summary = evaluate_predictions(baseline_rows, val_gold)

    train_results = []
    for min_confidence in ["low", "medium", "high"]:
        for min_count in [1, 2, 3, 4, 5]:
            train_component = predictions_from_responses(
                args.train_responses,
                gold_rows=train_gold,
                min_confidence=min_confidence,
                min_count=min_count,
            )
            train_summary = evaluate_predictions(train_component, [row for row in train_gold if row["Relation"] == "hasCapacity"])
            train_results.append(
                {
                    "min_confidence": min_confidence,
                    "min_count": min_count,
                    "train_capacity_f1": train_summary["hasCapacity"]["macro-f1"],
                    "train_capacity_p": train_summary["hasCapacity"]["macro-p"],
                    "train_capacity_r": train_summary["hasCapacity"]["macro-r"],
                    "train_empty": train_summary["hasCapacity"]["#empty preds"],
                }
            )
    train_results.sort(key=lambda row: (row["train_capacity_f1"], row["train_capacity_p"], row["train_capacity_r"]), reverse=True)
    selected = train_results[0]

    val_component = predictions_from_responses(
        args.val_responses,
        gold_rows=val_gold,
        min_confidence=selected["min_confidence"],
        min_count=selected["min_count"],
    )
    component_path = args.output_dir / "capacity_confidence_train_selected_component.jsonl"
    write_jsonl(component_path, val_component)
    component_summary = evaluate_predictions(val_component, [row for row in val_gold if row["Relation"] == "hasCapacity"])
    component_summary_path = component_path.with_suffix(".summary.json")
    component_summary_path.write_text(json.dumps(component_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    merged_rows = splice_relation(baseline_rows, val_component)
    merged_path = args.output_dir / "capacity_confidence_train_selected_replace_capacity.jsonl"
    write_jsonl(merged_path, merged_rows)
    merged_summary = evaluate_predictions(merged_rows, val_gold)
    merged_summary_path = merged_path.with_suffix(".summary.json")
    merged_summary_path.write_text(json.dumps(merged_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    changes = []
    by_key = {row_key(row): row for row in val_component}
    for row in baseline_rows:
        if row.get("Relation") != "hasCapacity":
            continue
        old = canonical_objects(row)
        new = canonical_objects(by_key[row_key(row)])
        if old != new:
            changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "new": new})
    changes_path = args.output_dir / "capacity_confidence_train_selected_changes.json"
    changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    report = {
        "goal": "train-calibrate confidence-labeled closed-book capacity responses and transfer selected threshold to validation",
        "train_responses": str(args.train_responses),
        "train_responses_sha256": sha256(args.train_responses),
        "val_responses": str(args.val_responses),
        "val_responses_sha256": sha256(args.val_responses),
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_capacity_f1": baseline_summary["hasCapacity"]["macro-f1"],
        "train_results": train_results,
        "selected": selected,
        "val_component": str(component_path),
        "val_component_sha256": sha256(component_path),
        "val_component_summary": str(component_summary_path),
        "val_component_summary_sha256": sha256(component_summary_path),
        "val_component_capacity_f1": component_summary["hasCapacity"]["macro-f1"],
        "val_component_capacity_p": component_summary["hasCapacity"]["macro-p"],
        "val_component_capacity_r": component_summary["hasCapacity"]["macro-r"],
        "merged": str(merged_path),
        "merged_sha256": sha256(merged_path),
        "merged_summary": str(merged_summary_path),
        "merged_summary_sha256": sha256(merged_summary_path),
        "merged_macro_f1": merged_summary["*** All Relations ***"]["macro-f1"],
        "merged_capacity_f1": merged_summary["hasCapacity"]["macro-f1"],
        "merged_capacity_p": merged_summary["hasCapacity"]["macro-p"],
        "merged_capacity_r": merged_summary["hasCapacity"]["macro-r"],
        "changed_rows": len(changes),
        "changes": str(changes_path),
        "changes_sha256": sha256(changes_path),
    }
    report_path = args.output_dir / "capacity_confidence_calibration_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "report_sha256": sha256(report_path),
                "selected": selected,
                "baseline_macro_f1": report["baseline_macro_f1"],
                "merged_macro_f1": report["merged_macro_f1"],
                "baseline_capacity_f1": report["baseline_capacity_f1"],
                "merged_capacity_f1": report["merged_capacity_f1"],
                "changed_rows": len(changes),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
