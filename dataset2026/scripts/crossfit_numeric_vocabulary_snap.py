#!/usr/bin/env python3
"""Evaluate fold-external numeric-vocabulary snapping on released train rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    parse_float,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def stable_fold(row: dict[str, Any], folds: int) -> int:
    digest = hashlib.sha256(f"{row['Relation']}::{row['SubjectEntity']}".encode()).hexdigest()
    return int(digest[:8], 16) % folds


def numeric_values(row: dict[str, Any]) -> list[float]:
    values = []
    for value in canonical_objects(row):
        parsed = parse_float(value)
        if parsed is not None and parsed > 0:
            values.append(parsed)
    return values


def format_number(value: float) -> str:
    if math.isclose(value, round(value), rel_tol=0, abs_tol=1e-9):
        return str(int(round(value)))
    return f"{value:.8f}".rstrip("0").rstrip(".")


def nearest_values(guesses: list[float], vocabulary: list[float], width: int) -> list[float]:
    if not guesses or not vocabulary:
        return []
    ranked = sorted(
        set(vocabulary),
        key=lambda value: (
            min(abs(math.log(value / guess)) for guess in guesses),
            value,
        ),
    )
    return ranked[:width]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--relation", choices=("hasArea", "hasCapacity"), required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--widths", default="1,2,3,4,5")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    gold = [row for row in read_jsonl(args.gold) if row["Relation"] == args.relation]
    prediction_map = {row_key(row): row for row in read_jsonl(args.predictions)}
    widths = [int(value) for value in args.widths.split(",") if value.strip()]
    policies = [(width, include_original) for width in widths for include_original in (False, True)]
    outputs: dict[tuple[int, bool], list[dict[str, Any]]] = {policy: [] for policy in policies}
    coverage = 0

    for target in gold:
        target_fold = stable_fold(target, args.folds)
        vocabulary = sorted(
            {
                value
                for row in gold
                if stable_fold(row, args.folds) != target_fold
                for value in numeric_values(row)
            }
        )
        target_values = numeric_values(target)
        coverage += int(any(value in vocabulary for value in target_values))
        base = prediction_map.get(row_key(target), prediction_row(target, []))
        guesses = numeric_values(base)
        original = canonical_objects(base)
        for width, include_original in policies:
            snapped = [format_number(value) for value in nearest_values(guesses, vocabulary, width)]
            values = original + snapped if include_original else snapped
            outputs[(width, include_original)].append(prediction_row(target, values))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = [prediction_map.get(row_key(row), prediction_row(row, [])) for row in gold]
    baseline_summary = evaluate_matching_predictions(baseline_rows, gold)
    results = []
    for (width, include_original), rows in outputs.items():
        name = f"{'union' if include_original else 'snap'}_k{width}"
        output = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(output, rows)
        summary = evaluate_matching_predictions(rows, gold)
        results.append(
            {
                "name": name,
                "width": width,
                "include_original": include_original,
                "macro_f1": summary[args.relation]["macro-f1"],
                "macro_precision": summary[args.relation]["macro-p"],
                "macro_recall": summary[args.relation]["macro-r"],
                "average_predictions": summary[args.relation]["avg. #preds"],
                "empty_predictions": summary[args.relation]["#empty preds"],
                "predictions": str(output),
                "predictions_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            }
        )
    results.sort(key=lambda item: (-item["macro_f1"], item["average_predictions"], item["name"]))
    report = {
        "purpose": "Five-fold released-train diagnostic; each target uses only numeric labels from other folds.",
        "gold": str(args.gold),
        "gold_sha256": hashlib.sha256(args.gold.read_bytes()).hexdigest(),
        "predictions": str(args.predictions),
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "relation": args.relation,
        "folds": args.folds,
        "rows": len(gold),
        "fold_external_exact_value_coverage": coverage,
        "baseline_macro_f1": baseline_summary[args.relation]["macro-f1"],
        "results": results,
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
