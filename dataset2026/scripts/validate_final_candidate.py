#!/usr/bin/env python3
"""Validate an LM-KBC prediction file and its optional submission ZIP."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


REQUIRED_KEYS = {"SubjectEntity", "Relation", "ObjectEntities"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: row is not an object")
            rows.append(row)
    return rows


def validate_rows(predictions: Path, input_path: Path) -> dict[str, Any]:
    rows = read_jsonl(predictions)
    input_rows = read_jsonl(input_path)
    expected_keys = [(row["SubjectEntity"], row["Relation"]) for row in input_rows]
    actual_keys: list[tuple[str, str]] = []
    relation_counts: Counter[str] = Counter()
    empty_rows = 0

    for index, row in enumerate(rows, start=1):
        if set(row) != REQUIRED_KEYS:
            raise ValueError(
                f"row {index}: expected keys {sorted(REQUIRED_KEYS)}, got {sorted(row)}"
            )
        subject = row["SubjectEntity"]
        relation = row["Relation"]
        objects = row["ObjectEntities"]
        if not isinstance(subject, str) or not isinstance(relation, str):
            raise ValueError(f"row {index}: subject and relation must be strings")
        if not isinstance(objects, list) or any(not isinstance(obj, str) for obj in objects):
            raise ValueError(f"row {index}: ObjectEntities must be a list of strings")
        if any(not obj.strip() for obj in objects):
            raise ValueError(f"row {index}: ObjectEntities contains an empty string")
        normalized = [obj.strip().casefold() for obj in objects]
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"row {index}: duplicate ObjectEntities")
        actual_keys.append((subject, relation))
        relation_counts[relation] += 1
        empty_rows += int(not objects)

    if len(actual_keys) != len(set(actual_keys)):
        raise ValueError("prediction file contains duplicate subject-relation keys")
    if actual_keys != expected_keys:
        missing = sorted(set(expected_keys) - set(actual_keys))[:5]
        extra = sorted(set(actual_keys) - set(expected_keys))[:5]
        raise ValueError(
            "prediction keys/order do not exactly match input; "
            f"missing sample={missing}, extra sample={extra}"
        )

    return {
        "row_count": len(rows),
        "unique_key_count": len(set(actual_keys)),
        "relation_counts": dict(sorted(relation_counts.items())),
        "empty_row_count": empty_rows,
        "schema_errors": 0,
        "duplicate_object_rows": 0,
        "exact_input_key_order": True,
    }


def validate_zip(zip_path: Path, predictions: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        if names != ["predictions.jsonl"]:
            raise ValueError(f"ZIP must contain only root predictions.jsonl, got {names}")
        if archive.read("predictions.jsonl") != predictions.read_bytes():
            raise ValueError("ZIP payload differs from predictions file")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--zip", dest="zip_path", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    report = validate_rows(args.predictions, args.input)
    if args.zip_path:
        validate_zip(args.zip_path, args.predictions)
        report["zip_valid"] = True
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
