#!/usr/bin/env python3
"""Analyze train/validation object-label overlap by relation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from lmkbc_utils import ROOT, canonical_objects, normalize_string, read_jsonl


def object_keys(row: dict) -> set[str]:
    return {normalize_string(obj) for obj in canonical_objects(row) if obj.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()

    train_rows = read_jsonl(args.train)
    val_rows = read_jsonl(args.val)
    train_labels = defaultdict(set)
    train_counts = defaultdict(Counter)
    for row in train_rows:
        relation = row["Relation"]
        for obj in canonical_objects(row):
            key = normalize_string(obj)
            if key:
                train_labels[relation].add(key)
                train_counts[relation][obj] += 1

    print("relation                      val_gold  overlap  overlap%  rows_any_overlap")
    for relation in sorted({row["Relation"] for row in val_rows}):
        val_rel_rows = [row for row in val_rows if row["Relation"] == relation]
        total = 0
        overlap = 0
        rows_any = 0
        for row in val_rel_rows:
            keys = object_keys(row)
            total += len(keys)
            hit = keys & train_labels[relation]
            overlap += len(hit)
            rows_any += bool(hit)
        pct = overlap / total * 100 if total else 0
        print(f"{relation:<29} {total:>8}  {overlap:>7}  {pct:>7.2f}  {rows_any:>16}")
        if train_counts[relation]:
            top = ", ".join(f"{label} ({count})" for label, count in train_counts[relation].most_common(args.top))
            print(f"  train top: {top}")


if __name__ == "__main__":
    main()

