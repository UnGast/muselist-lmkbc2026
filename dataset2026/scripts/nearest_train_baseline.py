#!/usr/bin/env python3
"""Predict objects from the most similar released train subject."""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, evaluate_matching_predictions, format_score_table, prediction_row, read_jsonl, write_jsonl


def subject_key(text: str) -> str:
    return " ".join(text.lower().replace("–", "-").replace("_", " ").split())


def object_values(row: dict[str, Any]) -> list[str]:
    values = []
    for item in row.get("ObjectEntities", []):
        if isinstance(item, list):
            if item:
                values.append(str(item[0]))
        elif str(item).strip():
            values.append(str(item))
    return values


def best_train_match(row: dict[str, Any], candidates: list[dict[str, Any]]) -> tuple[float, dict[str, Any] | None]:
    subject = subject_key(row["SubjectEntity"])
    best_score = -1.0
    best_row = None
    for candidate in candidates:
        score = difflib.SequenceMatcher(None, subject, subject_key(candidate["SubjectEntity"])).ratio()
        if score > best_score:
            best_score = score
            best_row = candidate
    return best_score, best_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relations", default="hasArea,hasCapacity")
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--top-report", type=Path)
    args = parser.parse_args()

    allowed = {item.strip() for item in args.relations.split(",") if item.strip()}
    train_by_relation: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(args.train):
        if row["Relation"] in allowed and object_values(row):
            train_by_relation.setdefault(row["Relation"], []).append(row)

    predictions = []
    report = []
    for row in read_jsonl(args.input):
        if row["Relation"] not in allowed:
            predictions.append(prediction_row(row, []))
            continue
        score, match = best_train_match(row, train_by_relation.get(row["Relation"], []))
        objects = object_values(match) if match is not None and score >= args.threshold else []
        predictions.append(prediction_row(row, objects))
        report.append({
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
            "score": score,
            "match": match["SubjectEntity"] if match is not None else None,
            "ObjectEntities": objects,
        })

    write_jsonl(args.output, predictions)
    if args.top_report:
        args.top_report.parent.mkdir(parents=True, exist_ok=True)
        args.top_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.gold.exists():
        print(format_score_table(evaluate_matching_predictions(predictions, read_jsonl(args.gold))))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
