#!/usr/bin/env python3
"""Leave-one-subject-out selection among fixed award prediction policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, format_score_table, read_jsonl, write_jsonl


def index(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["SubjectEntity"], row["Relation"]): row for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--candidate", action="append", required=True, help="LABEL=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates: list[tuple[str, dict[tuple[str, str], dict]]] = []
    for value in args.candidate:
        if "=" not in value:
            raise SystemExit("--candidate must be LABEL=PATH")
        label, path = value.split("=", 1)
        candidates.append((label, index(read_jsonl(Path(path)))))

    gold = [row for row in read_jsonl(args.gold) if row["Relation"] == "awardWonBy"]
    selected_rows = []
    folds = []
    for held_out in gold:
        train_gold = [row for row in gold if row["SubjectEntity"] != held_out["SubjectEntity"]]
        ranked = []
        for order, (label, prediction_index) in enumerate(candidates):
            train_predictions = [
                prediction_index[(row["SubjectEntity"], row["Relation"])] for row in train_gold
            ]
            score = evaluate_matching_predictions(train_predictions, train_gold)["awardWonBy"]["macro-f1"]
            ranked.append((score, -order, label, prediction_index))
        score, _, label, prediction_index = max(ranked)
        key = (held_out["SubjectEntity"], held_out["Relation"])
        selected_rows.append(prediction_index[key])
        folds.append({
            "held_out": held_out["SubjectEntity"],
            "selected": label,
            "selection_train_macro_f1": score,
            "all_train_scores": {item[2]: item[0] for item in ranked},
        })

    write_jsonl(args.output, selected_rows)
    summary = evaluate_matching_predictions(selected_rows, gold)
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output.with_suffix(".folds.json").write_text(
        json.dumps(folds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
