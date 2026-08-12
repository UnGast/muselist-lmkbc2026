#!/usr/bin/env python3
"""Compare LM-KBC prediction candidates on validation folds and bootstraps."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, read_jsonl


def parse_candidate(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=PATH")
    label, path = value.split("=", 1)
    return label, Path(path)


def row_key(row: dict) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def stable_fold(row: dict, folds: int) -> int:
    text = f"{row['Relation']}::{row['SubjectEntity']}"
    digest = hashlib.sha256(text.encode()).hexdigest()
    return int(digest[:8], 16) % folds


def matching_rows(rows: list[dict], keys: set[tuple[str, str]]) -> list[dict]:
    return [row for row in rows if row_key(row) in keys]


def score_rows(pred_rows: list[dict], gold_rows: list[dict]) -> float:
    return evaluate_matching_predictions(pred_rows, gold_rows)["*** All Relations ***"]["macro-f1"]


def relation_scores(pred_rows: list[dict], gold_rows: list[dict]) -> dict[str, float]:
    summary = evaluate_matching_predictions(pred_rows, gold_rows)
    return {
        relation: values["macro-f1"]
        for relation, values in summary.items()
        if relation != "*** All Relations ***"
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--baseline", type=parse_candidate, required=True)
    parser.add_argument("--candidate", type=parse_candidate, action="append", required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstraps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    gold_rows = read_jsonl(args.gold)
    gold_by_key = {row_key(row): row for row in gold_rows}
    labels = [args.baseline] + args.candidate
    predictions = {
        label: read_jsonl(path)
        for label, path in labels
    }
    pred_by_label_key = {
        label: {row_key(row): row for row in rows}
        for label, rows in predictions.items()
    }
    keys = sorted(set(gold_by_key) & set(pred_by_label_key[args.baseline[0]]))

    full = {}
    for label, _ in labels:
        pred_rows = [pred_by_label_key[label][key] for key in keys if key in pred_by_label_key[label]]
        gold_subset = [gold_by_key[key] for key in keys if key in pred_by_label_key[label]]
        full[label] = {
            "macro_f1": score_rows(pred_rows, gold_subset),
            "relations": relation_scores(pred_rows, gold_subset),
        }

    fold_scores = {}
    for label, _ in labels:
        fold_scores[label] = []
        for fold in range(args.folds):
            fold_keys = [key for key in keys if stable_fold(gold_by_key[key], args.folds) == fold and key in pred_by_label_key[label]]
            pred_rows = [pred_by_label_key[label][key] for key in fold_keys]
            gold_subset = [gold_by_key[key] for key in fold_keys]
            fold_scores[label].append(score_rows(pred_rows, gold_subset))

    rng = random.Random(args.seed)
    bootstrap = {}
    baseline_label = args.baseline[0]
    for label, _ in args.candidate:
        deltas = []
        for _ in range(args.bootstraps):
            sample_keys = [rng.choice(keys) for _ in keys]
            base_pred = [pred_by_label_key[baseline_label][key] for key in sample_keys if key in pred_by_label_key[baseline_label]]
            cand_pred = [pred_by_label_key[label][key] for key in sample_keys if key in pred_by_label_key[label]]
            gold_subset = [gold_by_key[key] for key in sample_keys if key in pred_by_label_key[baseline_label] and key in pred_by_label_key[label]]
            deltas.append(score_rows(cand_pred, gold_subset) - score_rows(base_pred, gold_subset))
        bootstrap[label] = {
            "delta_mean": sum(deltas) / len(deltas),
            "delta_p05": percentile(deltas, 0.05),
            "delta_p50": percentile(deltas, 0.50),
            "delta_p95": percentile(deltas, 0.95),
            "positive_rate": sum(1 for value in deltas if value > 0) / len(deltas),
        }

    report = {
        "gold": str(args.gold),
        "baseline": args.baseline[0],
        "candidates": [label for label, _ in args.candidate],
        "folds": args.folds,
        "bootstraps": args.bootstraps,
        "full": full,
        "fold_scores": fold_scores,
        "bootstrap_delta_vs_baseline": bootstrap,
    }

    print("label full_macro_f1 fold_min fold_mean fold_max")
    for label, _ in labels:
        values = fold_scores[label]
        print(f"{label} {full[label]['macro_f1']:.10f} {min(values):.10f} {sum(values)/len(values):.10f} {max(values):.10f}")
    print()
    print("delta_vs_baseline mean p05 p50 p95 positive_rate")
    for label, values in bootstrap.items():
        print(
            f"{label} {values['delta_mean']:.10f} {values['delta_p05']:.10f} "
            f"{values['delta_p50']:.10f} {values['delta_p95']:.10f} {values['positive_rate']:.3f}"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
