#!/usr/bin/env python3
"""Evaluate predeclared aggregation policies for numeric correction responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    normalize_string,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def normalize_numeric_surface(value: str) -> str:
    return value.replace(",", "").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    responses = read_jsonl(args.responses)
    gold = read_jsonl(args.gold)
    gold_map = {row_key(row): row for row in gold}
    baseline_map = {row_key(row): row for row in read_jsonl(args.baseline)}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    parse_errors = []
    for row in responses:
        try:
            parsed = parse_object_list(row.get("raw", ""))
        except Exception:
            parsed = []
            parse_errors.append(row.get("request_id"))
        grouped[row_key(row)].append({"frame": row["frame"], "values": parsed})

    frames = sorted({row["frame"] for row in responses})
    policies: dict[str, list[dict[str, Any]]] = {frame: [] for frame in frames}
    policies.update({"union": [], "consensus2": [], "baseline_union": []})
    diagnostics = []
    for key, calls in sorted(grouped.items()):
        subject, relation = key
        target = gold_map[key]
        by_frame = {call["frame"]: call["values"] for call in calls}
        all_values = [normalize_numeric_surface(value) for call in calls for value in call["values"]]
        representatives: dict[str, str] = {}
        counts: Counter[str] = Counter()
        for value in all_values:
            normalized = normalize_string(value)
            representatives.setdefault(normalized, value)
            counts[normalized] += 1
        union = [representatives[value] for value in counts]
        consensus = [representatives[value] for value, count in counts.items() if count >= 2]
        baseline = canonical_objects(baseline_map.get(key, {}))
        for frame in frames:
            policies[frame].append(prediction_row(target, by_frame.get(frame, [])))
        policies["union"].append(prediction_row(target, union))
        policies["consensus2"].append(prediction_row(target, consensus))
        policies["baseline_union"].append(prediction_row(target, baseline + union))
        diagnostics.append(
            {
                "SubjectEntity": subject,
                "Relation": relation,
                "baseline": baseline,
                "by_frame": by_frame,
                "union": union,
                "consensus2": consensus,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    policy_reports = {}
    for name, rows in policies.items():
        output = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(output, rows)
        policy_reports[name] = {
            "predictions": str(output),
            "predictions_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "summary": evaluate_matching_predictions(rows, gold),
        }
    diagnostics_path = args.output_dir / "diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n")
    report = {
        "purpose": "Train-only candidate-pool gate; no policy uses target labels.",
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "response_rows": len(responses),
        "target_rows": len(grouped),
        "parse_errors": parse_errors,
        "policies": policy_reports,
        "diagnostics": str(diagnostics_path),
        "diagnostics_sha256": hashlib.sha256(diagnostics_path.read_bytes()).hexdigest(),
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
