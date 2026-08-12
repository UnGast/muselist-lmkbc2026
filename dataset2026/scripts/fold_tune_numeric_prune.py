#!/usr/bin/env python3
"""Tune exact numeric drops on train folds and evaluate them on held-out folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, parse_float, prediction_row, read_jsonl, write_jsonl


def row_key(row: dict) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def stable_fold(row: dict, folds: int) -> int:
    digest = hashlib.sha256(f"{row['Relation']}::{row['SubjectEntity']}".encode()).hexdigest()
    return int(digest[:8], 16) % folds


def normalize_number(value: str) -> str | None:
    parsed = parse_float(value)
    if parsed is None:
        return None
    if abs(parsed - round(parsed)) < 1e-9:
        return str(int(round(parsed)))
    return ("%f" % parsed).rstrip("0").rstrip(".")


def filter_keys(rows: list[dict], keys: set[tuple[str, str]]) -> list[dict]:
    return [row for row in rows if row_key(row) in keys]


def score(rows: list[dict], gold_rows: list[dict]) -> float:
    return evaluate_matching_predictions(rows, gold_rows)["*** All Relations ***"]["macro-f1"]


def drop_values(rows: list[dict], relation: str, values: set[str]) -> list[dict]:
    out = []
    for row in rows:
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        if row["Relation"] == relation:
            objects = [value for value in objects if normalize_number(value) not in values]
        out.append(prediction_row(row, objects))
    return out


def tune_drops(
    train_rows: list[dict],
    train_gold: list[dict],
    relation: str,
    max_drops: int,
    min_gain: float,
) -> tuple[set[str], float]:
    current_rows = train_rows
    current_score = score(current_rows, train_gold)
    selected: set[str] = set()
    candidates = Counter(
        normalized
        for row in train_rows
        if row["Relation"] == relation
        for value in row.get("ObjectEntities", [])
        if (normalized := normalize_number(str(value))) is not None
    )
    while len(selected) < max_drops:
        best_score = current_score
        best_value = None
        for value in candidates:
            if value in selected:
                continue
            candidate_rows = drop_values(current_rows, relation, {value})
            candidate_score = score(candidate_rows, train_gold)
            if candidate_score > best_score:
                best_score = candidate_score
                best_value = value
        if best_value is None or best_score - current_score < min_gain:
            break
        selected.add(best_value)
        current_rows = drop_values(current_rows, relation, {best_value})
        current_score = best_score
    return selected, current_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-drops", type=int, default=40)
    parser.add_argument("--min-gain", type=float, default=0.0001)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold_rows = read_jsonl(args.gold)
    keys = {row_key(row) for row in rows if row["Relation"] == args.relation}
    gold_by_key = {row_key(row): row for row in gold_rows if row_key(row) in keys}
    report = []
    tuned_rows_all = []

    for fold in range(args.folds):
        heldout_keys = {
            key
            for key in keys
            if stable_fold(gold_by_key[key], args.folds) == fold
        }
        train_keys = keys - heldout_keys
        train_rows = filter_keys(rows, train_keys)
        train_gold = filter_keys(gold_rows, train_keys)
        heldout_rows = filter_keys(rows, heldout_keys)
        heldout_gold = filter_keys(gold_rows, heldout_keys)
        drops, train_score = tune_drops(train_rows, train_gold, args.relation, args.max_drops, args.min_gain)
        heldout_after = drop_values(heldout_rows, args.relation, drops)
        tuned_rows_all.extend(heldout_after)
        report.append({
            "fold": fold,
            "drops": sorted(drops),
            "drop_count": len(drops),
            "train_score_after": train_score,
            "heldout_before": score(heldout_rows, heldout_gold),
            "heldout_after": score(heldout_after, heldout_gold),
        })

    full_heldout_gold = filter_keys(gold_rows, {row_key(row) for row in tuned_rows_all})
    summary = evaluate_matching_predictions(tuned_rows_all, full_heldout_gold)
    output_report = {
        "predictions": str(args.predictions),
        "relation": args.relation,
        "folds": args.folds,
        "max_drops": args.max_drops,
        "fold_report": report,
        "crossfit_summary": summary,
    }
    print(json.dumps(output_report, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output_report, indent=2, ensure_ascii=False) + "\n")
        write_jsonl(args.output.with_suffix(".predictions.jsonl"), tuned_rows_all)
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
