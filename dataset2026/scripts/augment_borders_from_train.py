#!/usr/bin/env python3
"""Augment border predictions with reverse edges from released train labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, evaluate_matching_predictions, format_score_table, normalize_string, prediction_row, read_jsonl, write_jsonl


def aliases(item: Any) -> list[str]:
    if isinstance(item, list):
        return [str(value) for value in item if str(value).strip()]
    return [str(item)] if str(item).strip() else []


def build_reverse_train_borders(train_rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    reverse: dict[str, list[str]] = {}
    for row in train_rows:
        if row["Relation"] != "countryLandBordersCountry":
            continue
        subject = str(row["SubjectEntity"])
        for item in row.get("ObjectEntities", []):
            for value in aliases(item):
                reverse.setdefault(normalize_string(value), [])
                if subject not in reverse[normalize_string(value)]:
                    reverse[normalize_string(value)].append(subject)
    return reverse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    reverse = build_reverse_train_borders(read_jsonl(args.train))
    augmented = []
    report = []
    for row in read_jsonl(args.predictions):
        objects = [str(value) for value in row.get("ObjectEntities", [])]
        added = []
        if row["Relation"] == "countryLandBordersCountry":
            seen = {normalize_string(value) for value in objects}
            for candidate in reverse.get(normalize_string(row["SubjectEntity"]), []):
                key = normalize_string(candidate)
                if key != normalize_string(row["SubjectEntity"]) and key not in seen:
                    objects.append(candidate)
                    added.append(candidate)
                    seen.add(key)
        augmented.append(prediction_row(row, objects))
        if added:
            report.append({
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "added": added,
            })

    write_jsonl(args.output, augmented)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.gold.exists():
        print(format_score_table(evaluate_matching_predictions(augmented, read_jsonl(args.gold))))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
