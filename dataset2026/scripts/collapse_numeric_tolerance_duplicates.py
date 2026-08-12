#!/usr/bin/env python3
"""Collapse near-duplicate numeric predictions within a relation row."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, format_score_table, parse_float, read_jsonl, write_jsonl


def collapse_values(objects: list[str], tolerance: float) -> list[str]:
    numeric: list[tuple[str, float]] = []
    non_numeric: list[str] = []
    for obj in objects:
        value = parse_float(obj)
        if value is None or value <= 0:
            non_numeric.append(obj)
        else:
            numeric.append((obj, value))

    clusters: list[list[tuple[str, float]]] = []
    for obj, value in sorted(numeric, key=lambda item: item[1]):
        if not clusters:
            clusters.append([(obj, value)])
            continue
        current = clusters[-1]
        center = statistics.median(v for _, v in current)
        if abs(value - center) / center <= tolerance:
            current.append((obj, value))
        else:
            clusters.append([(obj, value)])

    replacements: dict[str, str] = {}
    for cluster in clusters:
        if len(cluster) == 1:
            replacements[cluster[0][0]] = cluster[0][0]
            continue
        median_value = statistics.median(v for _, v in cluster)
        keep = min(cluster, key=lambda item: (abs(item[1] - median_value), len(item[0])))[0]
        for obj, _ in cluster:
            replacements[obj] = keep

    collapsed: list[str] = []
    seen: set[str] = set()
    for obj in objects:
        replacement = replacements.get(obj, obj)
        if replacement in seen:
            continue
        seen.add(replacement)
        collapsed.append(replacement)
    return collapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()

    rows = deepcopy(read_jsonl(args.input))
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row["Relation"] not in {"hasArea", "hasCapacity"}:
            continue
        old_objects = canonical_objects(row)
        new_objects = collapse_values(old_objects, args.tolerance)
        if new_objects == old_objects:
            continue
        row["ObjectEntities"] = new_objects
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "old": "|".join(old_objects),
                "new": "|".join(new_objects),
            }
        )

    write_jsonl(args.output, rows)
    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))

    change_path = args.output.with_suffix(".changes.tsv")
    with change_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "Relation", "old", "new"], delimiter="\t")
        writer.writeheader()
        writer.writerows(changes)

    print(f"Wrote {args.output}")
    print(f"Wrote {change_path}")
    print(f"Changed rows: {len(changes)}")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
