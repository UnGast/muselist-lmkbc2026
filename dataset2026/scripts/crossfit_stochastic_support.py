#!/usr/bin/env python3
"""Cross-fit a support threshold for repeated same-model relation calls."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evaluate_stochastic_candidate_pool import aggregate, parsed_values, row_key
from lmkbc_utils import evaluate_matching_predictions, prediction_row, read_jsonl, write_jsonl


def build(keys: list[tuple[str, str]], grouped: dict, meta: dict, support: int) -> list[dict[str, Any]]:
    return [prediction_row(meta[key], aggregate(grouped[key], support, 1, False)) for key in sorted(keys)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[tuple[str, str], list[tuple[int, list[str]]]] = defaultdict(list)
    meta = {}
    for row in read_jsonl(args.responses):
        key = row_key(row)
        grouped[key].append((int(row.get("sample_index", 0)), parsed_values(row)))
        meta[key] = row
    keys = sorted(grouped)
    gold = read_jsonl(args.gold)
    sample_count = min(len(samples) for samples in grouped.values())
    thresholds = list(range(1, sample_count + 1))

    def score(selected_keys: list[tuple[str, str]], support: int) -> float:
        rows = build(selected_keys, grouped, meta, support)
        return evaluate_matching_predictions(rows, gold)[selected_keys[0][1]]["macro-f1"]

    full_scores = {support: score(keys, support) for support in thresholds}
    crossfit_rows = []
    selections = []
    for fold in range(args.folds):
        train_keys = [key for index, key in enumerate(keys) if index % args.folds != fold]
        heldout_keys = [key for index, key in enumerate(keys) if index % args.folds == fold]
        train_scores = {support: score(train_keys, support) for support in thresholds}
        selected = max(thresholds, key=lambda support: (train_scores[support], support))
        crossfit_rows.extend(build(heldout_keys, grouped, meta, selected))
        selections.append({"fold": fold, "support": selected, "train_f1": train_scores[selected], "heldout_rows": len(heldout_keys)})

    relation = keys[0][1]
    crossfit_summary = evaluate_matching_predictions(crossfit_rows, gold)[relation]
    final_support = max(thresholds, key=lambda support: (full_scores[support], support))
    final_rows = build(keys, grouped, meta, final_support)
    write_jsonl(args.output_dir / "crossfit.predictions.jsonl", crossfit_rows)
    write_jsonl(args.output_dir / "full_selected.predictions.jsonl", final_rows)
    report = {
        "purpose": "Five-fold train-only support-threshold selection for repeated same-model calls.",
        "relation": relation,
        "samples_per_row": sample_count,
        "thresholds_predeclared": thresholds,
        "full_scores": full_scores,
        "fold_selections": selections,
        "crossfit": crossfit_summary,
        "final_support": final_support,
        "final_f1": full_scores[final_support],
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
