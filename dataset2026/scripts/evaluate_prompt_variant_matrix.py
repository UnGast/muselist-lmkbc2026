#!/usr/bin/env python3
"""Evaluate prompt variants and fixed same-model consensus policies on a train gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    evaluate_matching_predictions,
    normalize_string,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variant_name(row: dict[str, Any]) -> str:
    strategy = str(row["request_id"]).split("-", 1)[0]
    return f"{row['Relation']}__{strategy}__{row['mode']}"


def parsed_objects(row: dict[str, Any]) -> list[str]:
    segment = final_answer_segment(raw_content(row))
    values = parse_object_list(segment)
    if row["Relation"] in {"hasArea", "hasCapacity"} and not any(parse_float(value) is not None for value in values):
        values = parse_numeric_candidates(segment)
    return values


def numeric_consensus(samples: list[list[str]], min_support: int) -> list[str]:
    per_variant = [[number for value in sample if (number := parse_float(value)) is not None] for sample in samples]
    candidates = [number for sample in per_variant for number in sample if number > 0]
    best: tuple[int, float, float, list[float]] | None = None
    for center in candidates:
        selected = []
        for sample in per_variant:
            nearby = [number for number in sample if abs(number - center) <= 0.05 * max(abs(number), abs(center))]
            if nearby:
                selected.append(min(nearby, key=lambda number: abs(number - center)))
        if len(selected) < min_support:
            continue
        median = statistics.median(selected)
        spread = max(abs(number - median) / max(abs(median), 1e-12) for number in selected)
        candidate = (len(selected), -spread, -abs(median - center), selected)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    if best is None:
        return []
    median = float(statistics.median(best[3]))
    return [str(int(round(median))) if median.is_integer() else str(median)]


def string_consensus(samples: list[list[str]], min_support: int) -> list[str]:
    votes = [sample[0] if sample else "" for sample in samples]
    counts = Counter(normalize_string(value) for value in votes if value)
    if not counts:
        return []
    winner, count = counts.most_common(1)[0]
    if count < min_support:
        return []
    return [next(value for value in votes if normalize_string(value) == winner)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    grouped: dict[str, dict[tuple[str, str], list[str]]] = defaultdict(dict)
    meta: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(args.responses):
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        grouped[variant_name(row)][key] = parsed_objects(row)
        meta[key] = row

    reports = []

    def evaluate(name: str, values: dict[tuple[str, str], list[str]]) -> None:
        predictions = [prediction_row(meta[key], objects) for key, objects in sorted(values.items())]
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, predictions)
        summary = evaluate_matching_predictions(predictions, gold)
        summary_path = path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        relation = next(iter(summary))
        reports.append({
            "name": name,
            "relation": relation,
            "f1": summary[relation]["macro-f1"],
            "precision": summary[relation]["macro-p"],
            "recall": summary[relation]["macro-r"],
            "predictions": str(path),
            "predictions_sha256": sha256(path),
        })

    for variant, values in sorted(grouped.items()):
        evaluate(variant, values)

    variants_by_relation: dict[str, list[str]] = defaultdict(list)
    for variant, values in grouped.items():
        relation = next(iter(values))[1]
        variants_by_relation[relation].append(variant)
    for relation, variants in sorted(variants_by_relation.items()):
        keys = sorted(key for key in meta if key[1] == relation)
        for min_support in range(1, len(variants) + 1):
            values = {}
            for key in keys:
                samples = [grouped[variant].get(key, []) for variant in sorted(variants)]
                values[key] = (
                    numeric_consensus(samples, min_support)
                    if relation in {"hasArea", "hasCapacity"}
                    else string_consensus(samples, min_support)
                )
            evaluate(f"{relation}__consensus_min{min_support}", values)

    if args.baseline:
        baseline_values = {
            (str(row["SubjectEntity"]), str(row["Relation"])): [str(value) for value in row.get("ObjectEntities", [])]
            for row in read_jsonl(args.baseline)
            if (str(row["SubjectEntity"]), str(row["Relation"])) in meta
        }
        for relation in sorted(variants_by_relation):
            evaluate(f"{relation}__source_demo_control", {key: value for key, value in baseline_values.items() if key[1] == relation})

    reports.sort(key=lambda row: (row["relation"], -row["f1"], -row["precision"], row["name"]))
    report_path = args.output_dir / "prompt_variant_matrix_report.json"
    report_path.write_text(json.dumps({
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "runs": reports,
    }, indent=2, ensure_ascii=False) + "\n")
    for row in reports:
        print(f"{row['relation']:28s} {row['f1']:.4f}  p={row['precision']:.4f} r={row['recall']:.4f}  {row['name']}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
