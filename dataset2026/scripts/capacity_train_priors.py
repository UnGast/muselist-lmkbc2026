#!/usr/bin/env python3
"""Predict capacity from released-train venue-type/location medians."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, format_score_table, prediction_row, read_jsonl, write_jsonl


VENUE_MARKERS = {
    "arena",
    "bowl",
    "center",
    "centre",
    "estadio",
    "estádio",
    "field",
    "ground",
    "oval",
    "park",
    "stade",
    "stadium",
}


def object_value(row: dict[str, Any]) -> float | None:
    objects = row.get("ObjectEntities", [])
    if not objects:
        return None
    value = objects[0][0] if isinstance(objects[0], list) and objects[0] else objects[0]
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def split_subject(subject: str) -> tuple[str, str]:
    if " in " in subject:
        return subject.rsplit(" in ", 1)
    return subject, ""


def tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-zÀ-ÿ0-9']+", text.lower())


def group_keys(subject: str) -> list[tuple[str, str]]:
    name, location = split_subject(subject)
    name_tokens = tokens(name)
    location_tokens = tokens(location)
    keys: list[tuple[str, str]] = []
    for n in (4, 3, 2, 1):
        if len(name_tokens) < n:
            continue
        suffix = " ".join(name_tokens[-n:])
        if any(marker in suffix for marker in VENUE_MARKERS):
            keys.append((f"suffix{n}", suffix))
    for marker in sorted(VENUE_MARKERS):
        if marker in name_tokens:
            keys.append(("type", marker))
    if location_tokens:
        keys.append(("location_last_token", location_tokens[-1]))
    return keys


def format_capacity(value: float) -> str:
    return str(int(value)) if abs(value - round(value)) < 1e-9 else str(value)


def build_medians(train_rows: list[dict[str, Any]], min_group_size: int) -> dict[tuple[str, str], float]:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in train_rows:
        if row["Relation"] != "hasCapacity":
            continue
        value = object_value(row)
        if value is None:
            continue
        for key in group_keys(row["SubjectEntity"]):
            groups[key].append(value)
    return {key: statistics.median(values) for key, values in groups.items() if len(values) >= min_group_size}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument("--max-preds", type=int, default=3)
    args = parser.parse_args()

    medians = build_medians(read_jsonl(args.train), args.min_group_size)
    predictions = []
    for row in read_jsonl(args.input):
        if row["Relation"] != "hasCapacity":
            predictions.append(prediction_row(row, []))
            continue
        objects = []
        seen = set()
        for key in group_keys(row["SubjectEntity"]):
            if key not in medians:
                continue
            value = format_capacity(medians[key])
            if value not in seen:
                seen.add(value)
                objects.append(value)
            if len(objects) >= args.max_preds:
                break
        predictions.append(prediction_row(row, objects))

    write_jsonl(args.output, predictions)
    if args.gold.exists():
        summary = evaluate_matching_predictions(predictions, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
