#!/usr/bin/env python3
"""Generate a no-LLM baseline for LM-KBC 2026 format/evaluation checks."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


NUMERIC_RELATIONS = {"hasArea", "hasCapacity"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def canonical_objects(row: dict) -> list[str]:
    objects = []
    for item in row["ObjectEntities"]:
        if isinstance(item, list):
            if item:
                objects.append(str(item[0]))
        else:
            objects.append(str(item))
    return objects


def parse_float(value: str) -> float | None:
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def build_relation_defaults(train_rows: list[dict]) -> dict[str, list[str]]:
    by_relation = defaultdict(list)
    for row in train_rows:
        by_relation[row["Relation"]].append(row)

    defaults = {}
    for relation, rows in by_relation.items():
        if relation in NUMERIC_RELATIONS:
            values = [
                parsed
                for row in rows
                for obj in canonical_objects(row)
                if (parsed := parse_float(obj)) is not None
            ]
            defaults[relation] = [str(statistics.median(values))] if values else []
            continue

        object_counts = Counter(
            obj
            for row in rows
            for obj in canonical_objects(row)
            if obj.strip()
        )
        non_empty_counts = [len(canonical_objects(row)) for row in rows if canonical_objects(row)]
        prediction_count = max(1, round(statistics.median(non_empty_counts))) if non_empty_counts else 0
        defaults[relation] = [obj for obj, _ in object_counts.most_common(prediction_count)]

    return defaults


def predict(input_rows: list[dict], defaults: dict[str, list[str]]) -> list[dict]:
    predictions = []
    for row in input_rows:
        predictions.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "ObjectEntities": defaults.get(row["Relation"], []),
            }
        )
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--input", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("output/local-baseline-val.jsonl"))
    args = parser.parse_args()

    defaults = build_relation_defaults(read_jsonl(args.train))
    predictions = predict(read_jsonl(args.input), defaults)
    write_jsonl(args.output, predictions)

    print(f"Wrote {len(predictions)} predictions to {args.output}")
    for relation, objects in sorted(defaults.items()):
        preview = ", ".join(objects[:5]) if objects else "<empty>"
        print(f"{relation}: {preview}")


if __name__ == "__main__":
    main()
