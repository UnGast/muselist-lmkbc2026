#!/usr/bin/env python3
"""Evaluate award verifier outputs after enforcing generator-candidate membership."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    normalize_string,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["SubjectEntity"]), str(row["Relation"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    candidate_rows = {key(row): row for row in read_jsonl(args.candidates)}
    allowed = {
        row_key: {normalize_string(value): value for value in canonical_objects(row)}
        for row_key, row in candidate_rows.items()
    }
    retained: dict[tuple[str, str], dict[int, list[str]]] = defaultdict(dict)
    rejected_additions: list[dict[str, Any]] = []
    for row in read_jsonl(args.responses):
        row_key = key(row)
        sample_index = int(row.get("sample_index", 0))
        values = parse_object_list(final_answer_segment(raw_content(row)))
        kept: list[str] = []
        seen: set[str] = set()
        for value in values:
            normalized = normalize_string(value)
            if normalized in allowed.get(row_key, {}) and normalized not in seen:
                kept.append(allowed[row_key][normalized])
                seen.add(normalized)
            elif normalized:
                rejected_additions.append({
                    "SubjectEntity": row_key[0],
                    "sample_index": sample_index,
                    "value": value,
                })
        retained[row_key][sample_index] = kept

    policies: dict[str, list[dict[str, Any]]] = {
        "generator": [],
        "verifier_0": [],
        "verifier_1": [],
        "verifier_union": [],
        "verifier_intersection": [],
    }
    for row_key in sorted(candidate_rows):
        source = candidate_rows[row_key]
        generator = canonical_objects(source)
        left = retained[row_key].get(0, [])
        right = retained[row_key].get(1, [])
        right_keys = {normalize_string(value) for value in right}
        union_map = {normalize_string(value): value for value in left + right}
        values_by_policy = {
            "generator": generator,
            "verifier_0": left,
            "verifier_1": right,
            "verifier_union": list(union_map.values()),
            "verifier_intersection": [value for value in left if normalize_string(value) in right_keys],
        }
        for name, values in values_by_policy.items():
            policies[name].append(prediction_row(source, values))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    report: dict[str, Any] = {
        "purpose": "Train-only fixed award verifier policy evaluation.",
        "candidates": str(args.candidates),
        "candidates_sha256": sha256(args.candidates),
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "rejected_non_candidate_outputs": len(rejected_additions),
        "rejected_addition_examples": rejected_additions[:25],
        "policies": {},
    }
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        summary = evaluate_matching_predictions(rows, gold)["awardWonBy"]
        report["policies"][name] = {
            "macro_f1": summary["macro-f1"],
            "macro_precision": summary["macro-p"],
            "macro_recall": summary["macro-r"],
            "average_predictions": summary["avg. #preds"],
            "empty_predictions": summary["#empty preds"],
            "predictions": str(path),
            "predictions_sha256": sha256(path),
        }
    report["ranking"] = sorted(
        report["policies"],
        key=lambda name: (-report["policies"][name]["macro_f1"], name),
    )
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
