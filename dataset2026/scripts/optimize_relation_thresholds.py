#!/usr/bin/env python3
"""Coordinate-ascent threshold tuning for saved raw model generations."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import (
    DEFAULT_RELATION_THRESHOLDS,
    aggregate_samples,
    evaluate_matching_predictions,
    format_score_table,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]


def grouped_raw(raw_rows: list[dict]) -> tuple[dict[tuple[int, str, str], list[list[str]]], dict[tuple[int, str, str], dict]]:
    grouped = defaultdict(list)
    meta = {}
    for row in raw_rows:
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[key].append(row.get("parsed", []))
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}
    return dict(grouped), meta


def predict(grouped: dict, meta: dict, thresholds: dict[str, float], min_count: int) -> list[dict]:
    return [
        prediction_row(
            meta[key],
            aggregate_samples(meta[key]["Relation"], samples, thresholds.get(meta[key]["Relation"]), min_count),
        )
        for key, samples in sorted(grouped.items())
    ]


def score(grouped: dict, meta: dict, gold_rows: list[dict], thresholds: dict[str, float], min_count: int) -> tuple[float, dict]:
    summary = evaluate_matching_predictions(predict(grouped, meta, thresholds, min_count), gold_rows)
    return summary["*** All Relations ***"]["macro-f1"], summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_jsonl", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--grid", default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.70,0.80")
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()

    raw_rows = read_jsonl(args.raw_jsonl)
    gold_rows = read_jsonl(args.gold)
    grouped, meta = grouped_raw(raw_rows)
    relations = sorted({row["Relation"] for row in raw_rows})
    thresholds = {relation: DEFAULT_RELATION_THRESHOLDS.get(relation, 0.35) for relation in relations}
    grid = [float(item) for item in args.grid.split(",")]

    best_score, best_summary = score(grouped, meta, gold_rows, thresholds, args.min_count)
    for _ in range(args.passes):
        changed = False
        for relation in relations:
            relation_best = (best_score, thresholds[relation], best_summary)
            for candidate in grid:
                trial = dict(thresholds)
                trial[relation] = candidate
                trial_score, trial_summary = score(grouped, meta, gold_rows, trial, args.min_count)
                if trial_score > relation_best[0]:
                    relation_best = (trial_score, candidate, trial_summary)
            if relation_best[1] != thresholds[relation]:
                thresholds[relation] = relation_best[1]
                best_score = relation_best[0]
                best_summary = relation_best[2]
                changed = True
        if not changed:
            break

    predictions = predict(grouped, meta, thresholds, args.min_count)
    output = args.output or args.raw_jsonl.parent / "predictions.optimized_thresholds.jsonl"
    write_jsonl(output, predictions)
    output.with_suffix(".thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")
    output.with_suffix(".summary.json").write_text(json.dumps(best_summary, indent=2, ensure_ascii=False) + "\n")
    print("Optimized thresholds:")
    print(json.dumps(thresholds, indent=2))
    print()
    print(format_score_table(best_summary))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
