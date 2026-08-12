#!/usr/bin/env python3
"""Evaluate fixed aggregation policies over repeated same-model responses."""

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
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


NUMERIC_RELATIONS = {"hasArea", "hasCapacity"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["SubjectEntity"]), str(row["Relation"])


def value_key(value: str, numeric: bool) -> str:
    if numeric:
        number = parse_float(value)
        if number is not None:
            return f"{number:.12g}"
    return normalize_string(value)


def parsed_values(row: dict[str, Any]) -> list[str]:
    segment = final_answer_segment(raw_content(row))
    values = parse_object_list(segment)
    if row["Relation"] in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in values):
        values = parse_numeric_candidates(segment)
    return [str(value) for value in values]


def aggregate(samples: list[tuple[int, list[str]]], support: int, top_k: int, numeric: bool) -> list[str]:
    counts: Counter[str] = Counter()
    first_seen: dict[str, tuple[int, int, str]] = {}
    for sample_index, values in sorted(samples):
        seen_in_sample: set[str] = set()
        for value_index, value in enumerate(values):
            key = value_key(value, numeric)
            if not key or key in seen_in_sample:
                continue
            seen_in_sample.add(key)
            counts[key] += 1
            first_seen.setdefault(key, (sample_index, value_index, value))
    ranked = sorted(
        (key for key, count in counts.items() if count >= support),
        key=lambda key: (-counts[key], first_seen[key][0], first_seen[key][1], key),
    )
    return [first_seen[key][2] for key in ranked[:top_k]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-top-k", type=int, default=4)
    args = parser.parse_args()

    grouped: dict[tuple[str, str], list[tuple[int, list[str]]]] = defaultdict(list)
    meta: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(args.responses):
        key = row_key(row)
        grouped[key].append((int(row.get("sample_index", 0)), parsed_values(row)))
        meta[key] = row
    if not grouped:
        raise SystemExit("No responses")

    sample_count = max(len(samples) for samples in grouped.values())
    relations = sorted({key[1] for key in grouped})
    if len(relations) != 1:
        raise SystemExit(f"Expected one relation, found {relations}")
    relation = relations[0]
    numeric = relation in NUMERIC_RELATIONS
    gold = read_jsonl(args.gold)
    policies: dict[str, list[dict[str, Any]]] = {}
    for support in range(1, sample_count + 1):
        for top_k in range(1, args.max_top_k + 1):
            name = f"support_{support}_top_{top_k}"
            policies[name] = [
                prediction_row(meta[key], aggregate(grouped[key], support, top_k, numeric))
                for key in sorted(grouped)
            ]
    for sample_index in range(sample_count):
        name = f"sample_{sample_index}"
        rows = []
        for key in sorted(grouped):
            by_index = {index: values for index, values in grouped[key]}
            rows.append(prediction_row(meta[key], by_index.get(sample_index, [])))
        policies[name] = rows

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "purpose": "Train-only fixed aggregation over repeated same-model calls.",
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "relation": relation,
        "target_rows": len(grouped),
        "samples_per_target": sample_count,
        "policies": {},
    }
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        summary = evaluate_matching_predictions(rows, gold)[relation]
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
    print(json.dumps({"report": str(report_path), "top": [
        {"name": name, **report["policies"][name]} for name in report["ranking"][:10]
    ]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
