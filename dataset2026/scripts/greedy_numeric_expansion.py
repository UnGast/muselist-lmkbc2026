#!/usr/bin/env python3
"""Greedily search deterministic numeric expansion stages on validation data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from expand_numeric_predictions import expanded_objects
from lmkbc_utils import evaluate_matching_predictions, parse_float, prediction_row, read_jsonl, write_jsonl


def parse_csv_floats(value: str) -> list[float | None]:
    out: list[float | None] = []
    for item in value.split(","):
        item = item.strip()
        out.append(None if item.lower() == "none" else float(item))
    return out


def parse_csv_ints(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def gold_number(row: dict) -> float | None:
    objects = row.get("ObjectEntities", [])
    if not objects:
        return None
    first = objects[0]
    if isinstance(first, list):
        first = first[0] if first else None
    return parse_float(first)


def numeric_row_score(objects: list[str], gold_value: float | None) -> tuple[float, float, float]:
    if not objects:
        precision = 1.0
        recall = 1.0 if gold_value is None else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        return f1, precision, recall
    tp = 0
    if gold_value not in (None, 0):
        for obj in objects:
            pred = parse_float(obj)
            if pred is not None and abs(pred - gold_value) / gold_value <= 0.05:
                tp = 1
                break
    precision = min(tp / len(objects), 1.0)
    recall = 1.0 if tp else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return f1, precision, recall


def relation_score(rows: list[dict], gold_by_key: dict[tuple[str, str], float | None], relation: str) -> tuple[float, float, float, float]:
    scores = []
    for row in rows:
        if row["Relation"] != relation:
            continue
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        scores.append((*numeric_row_score(objects, gold_by_key[(row["SubjectEntity"], relation)]), len(objects)))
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--min-gain", type=float, default=0.0001)
    parser.add_argument(
        "--factors",
        default="0.25,0.33,0.4,0.5,0.6,0.67,0.75,0.8,0.83,0.85,0.88,0.9,0.92,0.94,0.96,1.04,1.06,1.08,1.1,1.12,1.15,1.18,1.2,1.25,1.3,1.4,1.5,1.67,2.0,2.5,3.0",
    )
    parser.add_argument(
        "--mins",
        default="none,5,10,25,50,100,150,200,250,500,750,1000,1250,1500,2000,2500,3000,4000,5000,8000,10000,12000,15000,20000,30000,50000",
    )
    parser.add_argument(
        "--maxs",
        default="none,25,50,100,150,200,250,500,750,1000,1500,2000,2500,3000,5000,8000,10000,12000,15000,20000,30000,50000,100000",
    )
    parser.add_argument("--max-objects", default="0,2,3,4,5,6,7,8")
    args = parser.parse_args()

    factors = [float(item) for item in args.factors.split(",") if item.strip()]
    mins = parse_csv_floats(args.mins)
    maxs = parse_csv_floats(args.maxs)
    max_objects_options = parse_csv_ints(args.max_objects)
    gold_rows = read_jsonl(args.gold)
    gold_by_key = {
        (row["SubjectEntity"], row["Relation"]): gold_number(row)
        for row in gold_rows
        if row["Relation"] == args.relation
    }
    current = read_jsonl(args.predictions)
    current_score = relation_score(current, gold_by_key, args.relation)
    stages = []

    print(f"start f1={current_score[0]:.12f} p={current_score[1]:.4f} r={current_score[2]:.4f} avg={current_score[3]:.2f}")
    for round_index in range(1, args.rounds + 1):
        best = (current_score, None, current)
        for factor in factors:
            for min_value in mins:
                for max_value in maxs:
                    if min_value is not None and max_value is not None and min_value > max_value:
                        continue
                    for max_objects in max_objects_options:
                        candidate = apply_stage(current, args.relation, factor, min_value, max_value, max_objects)
                        candidate_score = relation_score(candidate, gold_by_key, args.relation)
                        if candidate_score[:3] > best[0][:3]:
                            best = (candidate_score, (factor, min_value, max_value, max_objects), candidate)
        gain = best[0][0] - current_score[0]
        if best[1] is None or gain < args.min_gain:
            print(f"round {round_index}: no gain >= {args.min_gain}")
            break
        factor, min_value, max_value, max_objects = best[1]
        stages.append({
            "round": round_index,
            "factor": factor,
            "min_value": min_value,
            "max_value": max_value,
            "max_objects": max_objects,
            "macro_f1": best[0][0],
            "macro_p": best[0][1],
            "macro_r": best[0][2],
            "avg_preds": best[0][3],
        })
        current_score = best[0]
        current = best[2]
        print(
            f"round {round_index}: f1={current_score[0]:.12f} p={current_score[1]:.4f} "
            f"r={current_score[2]:.4f} avg={current_score[3]:.2f} "
            f"factor={factor} min={min_value} max={max_value} max_objects={max_objects}"
        )

    write_jsonl(args.output, current)
    summary = evaluate_matching_predictions(current, gold_rows)
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    report = {
        "input": str(args.predictions),
        "relation": args.relation,
        "stages": stages,
        "final": {
            "macro_f1": current_score[0],
            "macro_p": current_score[1],
            "macro_r": current_score[2],
            "avg_preds": current_score[3],
        },
    }
    report_path = args.report or args.output.with_suffix(".greedy_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.output}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
