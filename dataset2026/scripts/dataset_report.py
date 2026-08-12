#!/usr/bin/env python3
"""Summarize LM-KBC 2026 splits by relation."""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import ROOT, canonical_objects, read_jsonl


def summarize(rows: list[dict]) -> dict[str, dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["Relation"]].append(row)
    report = {}
    for relation, rel_rows in sorted(grouped.items()):
        sizes = [len(canonical_objects(row)) for row in rel_rows]
        report[relation] = {
            "rows": len(rel_rows),
            "empty": sum(1 for size in sizes if size == 0),
            "non_empty": sum(1 for size in sizes if size > 0),
            "min_objects": min(sizes),
            "median_objects": statistics.median(sizes),
            "mean_objects": sum(sizes) / len(sizes),
            "max_objects": max(sizes),
        }
    return report


def print_report(name: str, rows: list[dict], labels_hidden: bool = False) -> None:
    print(f"\n{name}")
    print("=" * len(name))
    if labels_hidden:
        print("ObjectEntities are empty placeholders in this released split; do not treat these as gold labels.")
    print("relation                      rows  empty  empty%  median  mean    max")
    for relation, stats in summarize(rows).items():
        empty_pct = stats["empty"] / stats["rows"] * 100
        print(
            f"{relation:<29} {stats['rows']:>4}  {stats['empty']:>5}  "
            f"{empty_pct:>5.1f}  {stats['median_objects']:>6.1f}  "
            f"{stats['mean_objects']:>6.2f}  {stats['max_objects']:>3}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--val", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "test.jsonl")
    args = parser.parse_args()

    for name, path in [("train", args.train), ("val", args.val), ("test", args.test)]:
        if path.exists():
            rows = read_jsonl(path)
            labels_hidden = name == "test" and rows and all(len(canonical_objects(row)) == 0 for row in rows)
            print_report(name, rows, labels_hidden)


if __name__ == "__main__":
    main()
