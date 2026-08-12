#!/usr/bin/env python3
"""Evaluate fixed support policies for multi-frame single-valued string outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    evaluate_matching_predictions,
    normalize_string,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["SubjectEntity"]), str(row["Relation"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    grouped: dict[tuple[str, str], list[tuple[int, list[str]]]] = defaultdict(list)
    meta: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(args.responses):
        values = parse_object_list(final_answer_segment(raw_content(row)))[:1]
        key = row_key(row)
        grouped[key].append((int(row.get("sample_index", row.get("frame_index", 0))), values))
        meta[key] = row

    frame_indices = sorted({index for calls in grouped.values() for index, _ in calls})
    policies: dict[str, list[dict[str, Any]]] = {
        f"frame_{index}": [] for index in frame_indices
    }
    for support in range(1, len(frame_indices) + 1):
        policies[f"support_{support}"] = []

    for key in sorted(grouped):
        by_frame = dict(grouped[key])
        for index in frame_indices:
            policies[f"frame_{index}"].append(prediction_row(meta[key], by_frame.get(index, [])))

        display: dict[str, str] = {}
        counts: Counter[str] = Counter()
        for _, values in grouped[key]:
            if values:
                normalized = normalize_string(values[0])
                counts[normalized] += 1
                display.setdefault(normalized, values[0])
        ranked = sorted(counts, key=lambda value: (-counts[value], value))
        for support in range(1, len(frame_indices) + 1):
            winner = ranked[0] if ranked and counts[ranked[0]] >= support else None
            values = [display[winner]] if winner else []
            policies[f"support_{support}"].append(prediction_row(meta[key], values))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "purpose": "Train-only fixed frame/support evaluation for a single-valued string relation.",
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "frame_indices": frame_indices,
        "target_rows": len(grouped),
        "policies": {},
    }
    gold = read_jsonl(args.gold)
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        summary = evaluate_matching_predictions(rows, gold)
        relation = next(key for key in summary if key != "*** All Relations ***")
        report["policies"][name] = {
            "macro_f1": summary[relation]["macro-f1"],
            "macro_precision": summary[relation]["macro-p"],
            "macro_recall": summary[relation]["macro-r"],
            "empty_predictions": summary[relation]["#empty preds"],
            "predictions": str(path),
            "predictions_sha256": sha256(path),
        }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
