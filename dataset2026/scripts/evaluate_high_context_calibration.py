#!/usr/bin/env python3
"""Evaluate fixed aggregation policies for high-context calibration responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    evaluate_matching_predictions,
    normalize_string,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    responses = read_jsonl(args.responses)
    gold = read_jsonl(args.gold)
    gold_map = {key(row): row for row in gold}
    grouped: dict[tuple[str, str], list[tuple[str, list[str]]]] = defaultdict(list)
    parse_errors = []
    for row in responses:
        values = parse_object_list(row.get("raw", ""))
        if row.get("raw") and not values:
            parsed_empty = "[]" in row.get("raw", "")
            if not parsed_empty:
                parse_errors.append(row["request_id"])
        grouped[key(row)].append((row["calibration_mode"], values[:1]))

    modes = sorted({mode for calls in grouped.values() for mode, _ in calls})
    policies: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    policies.update({"majority2": [], "union": []})
    diagnostics = []
    for target_key, calls in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        target = gold_map[target_key]
        by_mode = {mode: values for mode, values in calls}
        representatives = {}
        counts = Counter()
        ordered = []
        for mode in modes:
            for value in by_mode.get(mode, []):
                normalized = normalize_string(value)
                if normalized:
                    representatives.setdefault(normalized, value)
                    counts[normalized] += 1
                    if normalized not in ordered:
                        ordered.append(normalized)
        majority = [representatives[value] for value, count in counts.items() if count >= 2]
        majority.sort(key=lambda value: (-counts[normalize_string(value)], normalize_string(value)))
        union = [representatives[value] for value in ordered]
        for mode in modes:
            policies[mode].append(prediction_row(target, by_mode.get(mode, [])))
        policies["majority2"].append(prediction_row(target, majority[:1]))
        policies["union"].append(prediction_row(target, union))
        diagnostics.append(
            {
                "SubjectEntity": target_key[0],
                "Relation": target_key[1],
                "by_mode": by_mode,
                "majority2": majority[:1],
                "union": union,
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
        "purpose": "Train-only high-context ICL gate with predeclared fixed policies.",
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
