#!/usr/bin/env python3
"""Add released-train reverse border edges for matching subjects."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, format_score_table, normalize_string, read_jsonl, write_jsonl


def train_reverse_edges(train_rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    reverse: dict[str, dict[str, str]] = {}
    for row in train_rows:
        if row["Relation"] != "countryLandBordersCountry":
            continue
        subject = row["SubjectEntity"]
        for obj in canonical_objects(row):
            key = normalize_string(obj)
            if not key:
                continue
            reverse.setdefault(key, {})
            reverse[key].setdefault(normalize_string(subject), subject)
    return reverse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reverse = train_reverse_edges(read_jsonl(args.train))
    rows = deepcopy(read_jsonl(args.input))
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row["Relation"] != "countryLandBordersCountry":
            continue
        old = canonical_objects(row)
        seen = {normalize_string(obj) for obj in old}
        additions = [
            label
            for key, label in reverse.get(normalize_string(row["SubjectEntity"]), {}).items()
            if key not in seen
        ]
        if not additions:
            continue
        row["ObjectEntities"] = old + additions
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "old": "|".join(old),
                "added": "|".join(additions),
                "new": "|".join(row["ObjectEntities"]),
            }
        )

    write_jsonl(args.output, rows)
    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))

    with args.output.with_suffix(".changes.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "old", "added", "new"], delimiter="\t")
        writer.writeheader()
        writer.writerows(changes)

    print(f"Wrote {args.output}")
    print(f"Changed rows: {len(changes)}")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
