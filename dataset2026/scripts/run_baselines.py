#!/usr/bin/env python3
"""Run deterministic LM-KBC 2026 baselines and score them on validation."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from lmkbc_utils import (
    NUMERIC_RELATIONS,
    SET_RELATIONS,
    canonical_objects,
    evaluate_predictions,
    format_score_table,
    parse_float,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]


def by_relation(rows: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["Relation"]].append(row)
    return dict(grouped)


def numeric_median(rows: list[dict], relation: str) -> list[str]:
    values = [
        parsed
        for row in rows
        if row["Relation"] == relation
        for obj in canonical_objects(row)
        if (parsed := parse_float(obj)) is not None
    ]
    if not values:
        return []
    median = statistics.median(values)
    if median == int(median):
        return [str(int(median))]
    return [str(median)]


def top_objects(rows: list[dict], relation: str, k: int) -> list[str]:
    counts = Counter(
        obj
        for row in rows
        if row["Relation"] == relation
        for obj in canonical_objects(row)
        if obj.strip()
    )
    return [obj for obj, _ in counts.most_common(k)]


def relation_default_counts(train_rows: list[dict]) -> dict[str, int]:
    counts = {}
    for relation, rows in by_relation(train_rows).items():
        non_empty = [len(canonical_objects(row)) for row in rows if canonical_objects(row)]
        counts[relation] = max(1, round(statistics.median(non_empty))) if non_empty else 0
    return counts


def baseline_empty(input_rows: list[dict], train_rows: list[dict]) -> list[dict]:
    return [prediction_row(row, []) for row in input_rows]


def baseline_relation_default(input_rows: list[dict], train_rows: list[dict]) -> list[dict]:
    default_counts = relation_default_counts(train_rows)
    defaults = {}
    for relation in default_counts:
        if relation in NUMERIC_RELATIONS:
            defaults[relation] = numeric_median(train_rows, relation)
        else:
            defaults[relation] = top_objects(train_rows, relation, default_counts[relation])
    return [prediction_row(row, defaults.get(row["Relation"], [])) for row in input_rows]


def baseline_high_precision(input_rows: list[dict], train_rows: list[dict]) -> list[dict]:
    """A deliberately conservative prior: abstain except for numeric medians."""
    return [
        prediction_row(row, numeric_median(train_rows, row["Relation"]) if row["Relation"] in NUMERIC_RELATIONS else [])
        for row in input_rows
    ]


def baseline_topk(input_rows: list[dict], train_rows: list[dict], k_by_relation: dict[str, int]) -> list[dict]:
    defaults = {}
    for relation, k in k_by_relation.items():
        if relation in NUMERIC_RELATIONS:
            defaults[relation] = numeric_median(train_rows, relation)
        else:
            defaults[relation] = top_objects(train_rows, relation, k)
    return [prediction_row(row, defaults.get(row["Relation"], [])) for row in input_rows]


def baseline_relation_priors(input_rows: list[dict], train_rows: list[dict]) -> list[dict]:
    """Hand-tuned prior baseline from train/val structural analysis."""
    k_by_relation = {
        "awardWonBy": 0,
        "companyTradesAtStockExchange": 5,
        "countryLandBordersCountry": 8,
        "personHasCityOfDeath": 0,
    }
    predictions = []
    for row in input_rows:
        relation = row["Relation"]
        if relation in NUMERIC_RELATIONS:
            objects = numeric_median(train_rows, relation)
        else:
            objects = top_objects(train_rows, relation, k_by_relation.get(relation, 0))
        predictions.append(prediction_row(row, objects))
    return predictions


def optimize_topk_on_val(train_rows: list[dict], val_rows: list[dict], max_k: int = 60) -> tuple[dict[str, int], list[dict]]:
    """Tune fixed top-k priors on validation for analysis only."""
    relations = sorted({row["Relation"] for row in val_rows})
    best_k = {}
    for relation in relations:
        if relation in NUMERIC_RELATIONS:
            best_k[relation] = 1
            continue
        best_score = -1.0
        best = 0
        for k in range(0, max_k + 1):
            preds = baseline_topk(
                [row for row in val_rows if row["Relation"] == relation],
                train_rows,
                {relation: k},
            )
            summary = evaluate_predictions(preds, [row for row in val_rows if row["Relation"] == relation])
            score = summary[relation]["macro-f1"]
            if score > best_score:
                best_score = score
                best = k
        best_k[relation] = best
    return best_k, baseline_topk(val_rows, train_rows, best_k)


def run_experiment(name: str, preds: list[dict], val_rows: list[dict], output_dir: Path) -> dict:
    pred_path = output_dir / f"{name}.jsonl"
    write_jsonl(pred_path, preds)
    summary = evaluate_predictions(preds, val_rows)
    summary_path = output_dir / f"{name}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return {"name": name, "path": str(pred_path), "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "baselines")
    parser.add_argument("--max-k", type=int, default=60)
    args = parser.parse_args()

    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.val)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    experiments = [
        run_experiment("empty", baseline_empty(val_rows, train_rows), val_rows, args.output_dir),
        run_experiment("high_precision", baseline_high_precision(val_rows, train_rows), val_rows, args.output_dir),
        run_experiment("relation_default", baseline_relation_default(val_rows, train_rows), val_rows, args.output_dir),
        run_experiment("relation_priors", baseline_relation_priors(val_rows, train_rows), val_rows, args.output_dir),
    ]

    for k in [1, 3, 5, 10, 20, 40]:
        k_by_relation = {relation: k for relation in SET_RELATIONS}
        experiments.append(run_experiment(f"top{k}", baseline_topk(val_rows, train_rows, k_by_relation), val_rows, args.output_dir))

    tuned_k, tuned_preds = optimize_topk_on_val(train_rows, val_rows, args.max_k)
    (args.output_dir / "oracle_tuned_topk.config.json").write_text(json.dumps(tuned_k, indent=2) + "\n")
    experiments.append(run_experiment("oracle_tuned_topk", tuned_preds, val_rows, args.output_dir))

    print("Validation baseline comparison")
    print("==============================")
    for experiment in experiments:
        all_rel = experiment["summary"]["*** All Relations ***"]
        print(
            f"{experiment['name']:<20} macro_f1={all_rel['macro-f1']:.4f} "
            f"macro_p={all_rel['macro-p']:.4f} macro_r={all_rel['macro-r']:.4f} "
            f"micro_f1={all_rel['micro-f1']:.4f}"
        )
    print()
    print("Best per-relation top-k values tuned on val for analysis only:")
    print(json.dumps(tuned_k, indent=2))
    print()
    print("Best deterministic prior table:")
    print(format_score_table(experiments[-1]["summary"]))


if __name__ == "__main__":
    main()
