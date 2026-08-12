#!/usr/bin/env python3
"""Tune numeric expansion stages on train folds and evaluate held-out folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from expand_numeric_predictions import expanded_objects
from greedy_numeric_expansion import gold_number, numeric_row_score, parse_csv_floats, parse_csv_ints
from lmkbc_utils import evaluate_matching_predictions, prediction_row, read_jsonl, write_jsonl


def row_key(row: dict) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def stable_fold(row: dict, folds: int) -> int:
    digest = hashlib.sha256(f"{row['Relation']}::{row['SubjectEntity']}".encode()).hexdigest()
    return int(digest[:8], 16) % folds


def filter_keys(rows: list[dict], keys: set[tuple[str, str]]) -> list[dict]:
    return [row for row in rows if row_key(row) in keys]


def relation_score(rows: list[dict], gold_by_key: dict[tuple[str, str], float | None], relation: str) -> tuple[float, float, float, float]:
    scores = []
    for row in rows:
        if row["Relation"] != relation:
            continue
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        scores.append((*numeric_row_score(objects, gold_by_key[row_key(row)]), len(objects)))
    count = len(scores)
    return (
        sum(score[0] for score in scores) / count,
        sum(score[1] for score in scores) / count,
        sum(score[2] for score in scores) / count,
        sum(score[3] for score in scores) / count,
    )


def apply_stage(
    rows: list[dict],
    relation: str,
    factor: float,
    min_value: float | None,
    max_value: float | None,
    max_objects: int,
) -> list[dict]:
    out = []
    for row in rows:
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        if row["Relation"] == relation:
            objects = expanded_objects(objects, [factor], max_objects, min_value, max_value)
        out.append(prediction_row(row, objects))
    return out


def tune_stages(
    train_rows: list[dict],
    gold_by_key: dict[tuple[str, str], float | None],
    relation: str,
    rounds: int,
    min_gain: float,
    factors: list[float],
    mins: list[float | None],
    maxs: list[float | None],
    max_objects_options: list[int],
) -> tuple[list[dict], tuple[float, float, float, float]]:
    current = train_rows
    current_score = relation_score(current, gold_by_key, relation)
    stages = []
    for round_index in range(1, rounds + 1):
        best = (current_score, None, current)
        for factor in factors:
            for min_value in mins:
                for max_value in maxs:
                    if min_value is not None and max_value is not None and min_value > max_value:
                        continue
                    for max_objects in max_objects_options:
                        candidate = apply_stage(current, relation, factor, min_value, max_value, max_objects)
                        candidate_score = relation_score(candidate, gold_by_key, relation)
                        if candidate_score[:3] > best[0][:3]:
                            best = (candidate_score, (factor, min_value, max_value, max_objects), candidate)
        gain = best[0][0] - current_score[0]
        if best[1] is None or gain < min_gain:
            break
        factor, min_value, max_value, max_objects = best[1]
        stages.append(
            {
                "round": round_index,
                "factor": factor,
                "min_value": min_value,
                "max_value": max_value,
                "max_objects": max_objects,
                "train_macro_f1": best[0][0],
                "train_macro_p": best[0][1],
                "train_macro_r": best[0][2],
                "train_avg_preds": best[0][3],
            }
        )
        current_score = best[0]
        current = best[2]
    return stages, current_score


def apply_stages(rows: list[dict], relation: str, stages: list[dict]) -> list[dict]:
    out = rows
    for stage in stages:
        out = apply_stage(
            out,
            relation,
            float(stage["factor"]),
            stage["min_value"],
            stage["max_value"],
            int(stage["max_objects"]),
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--min-gain", type=float, default=0.0001)
    parser.add_argument("--factors", default="0.5,0.67,0.75,0.8,0.9,0.95,1.05,1.1,1.2,1.25,1.5,2.0")
    parser.add_argument("--mins", default="none,50,100,150,200,500,1000,2000,5000,10000,20000")
    parser.add_argument("--maxs", default="none,100,150,200,500,1000,2000,5000,10000,20000,50000")
    parser.add_argument("--max-objects", default="2,3,4,5")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold_rows = read_jsonl(args.gold)
    keys = {row_key(row) for row in rows if row["Relation"] == args.relation}
    gold_by_key = {
        row_key(row): gold_number(row)
        for row in gold_rows
        if row_key(row) in keys
    }
    factors = [float(item) for item in args.factors.split(",") if item.strip()]
    mins = parse_csv_floats(args.mins)
    maxs = parse_csv_floats(args.maxs)
    max_objects_options = parse_csv_ints(args.max_objects)

    report = []
    tuned_rows_all = []
    for fold in range(args.folds):
        heldout_keys = {key for key in keys if stable_fold(next(row for row in gold_rows if row_key(row) == key), args.folds) == fold}
        train_keys = keys - heldout_keys
        train_rows = filter_keys(rows, train_keys)
        heldout_rows = filter_keys(rows, heldout_keys)
        stages, train_score_after = tune_stages(
            train_rows,
            gold_by_key,
            args.relation,
            args.rounds,
            args.min_gain,
            factors,
            mins,
            maxs,
            max_objects_options,
        )
        heldout_after = apply_stages(heldout_rows, args.relation, stages)
        tuned_rows_all.extend(heldout_after)
        report.append(
            {
                "fold": fold,
                "stages": stages,
                "stage_count": len(stages),
                "train_score_after": train_score_after,
                "heldout_before": relation_score(heldout_rows, gold_by_key, args.relation),
                "heldout_after": relation_score(heldout_after, gold_by_key, args.relation),
            }
        )

    heldout_gold = filter_keys(gold_rows, {row_key(row) for row in tuned_rows_all})
    summary = evaluate_matching_predictions(tuned_rows_all, heldout_gold)
    output_report = {
        "predictions": str(args.predictions),
        "relation": args.relation,
        "folds": args.folds,
        "rounds": args.rounds,
        "min_gain": args.min_gain,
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
