#!/usr/bin/env python3
"""Leave-one-out diagnostic for released-train capacity nearest neighbors."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, prediction_row, read_jsonl


def similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, normalize_string(left), normalize_string(right)).ratio()


def best_other_train_match(row: dict, rows: list[dict]) -> tuple[float, dict | None]:
    best_score = -1.0
    best_row = None
    for candidate in rows:
        if candidate["SubjectEntity"] == row["SubjectEntity"]:
            continue
        score = similarity(row["SubjectEntity"], candidate["SubjectEntity"])
        if score > best_score:
            best_score = score
            best_row = candidate
    return best_score, best_row


def parse_thresholds(raw: str) -> list[float]:
    return [float(item) for item in raw.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--thresholds", default=",".join(f"{value / 100:.2f}" for value in range(20, 81, 5)))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [
        row
        for row in read_jsonl(args.train)
        if row["Relation"] == "hasCapacity" and canonical_objects(row)
    ]
    nearest = {
        row["SubjectEntity"]: best_other_train_match(row, rows)
        for row in rows
    }
    report = []
    for threshold in parse_thresholds(args.thresholds):
        predictions = []
        covered = 0
        for row in rows:
            score, match = nearest[row["SubjectEntity"]]
            objects = canonical_objects(match) if match is not None and score >= threshold else []
            if objects:
                covered += 1
            predictions.append(prediction_row(row, objects))
        summary = evaluate_matching_predictions(predictions, rows)["hasCapacity"]
        report.append(
            {
                "threshold": threshold,
                "covered": covered,
                "macro_f1": summary["macro-f1"],
                "macro_p": summary["macro-p"],
                "macro_r": summary["macro-r"],
                "avg_preds": summary["avg. #preds"],
                "empty": summary["#empty preds"],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("threshold covered macro_f1 macro_p macro_r")
    for item in report:
        print(
            f"{item['threshold']:.2f} {item['covered']} {item['macro_f1']:.4f} "
            f"{item['macro_p']:.4f} {item['macro_r']:.4f}"
        )
    print(f"Wrote {args.output}")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
