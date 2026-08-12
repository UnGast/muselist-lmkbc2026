#!/usr/bin/env python3
"""Filter current death-city predictions by agreement with saved death prompts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    format_score_table,
    normalize_string,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=PATH")
    label, path = value.split("=", 1)
    return label, Path(path)


def source_mentions(path: Path) -> dict[str, set[str]]:
    by_subject: dict[str, set[str]] = defaultdict(set)
    for row in read_jsonl(path):
        if row.get("Relation") != "personHasCityOfDeath":
            continue
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(row.get("raw", ""))
        for value in parsed:
            key = normalize_string(str(value))
            if key:
                by_subject[row["SubjectEntity"]].add(key)
    return by_subject


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--source", type=parse_source, action="append", required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-sources", type=int, default=1)
    args = parser.parse_args()

    sources = [(label, source_mentions(path)) for label, path in args.source]
    rows: list[dict[str, Any]] = []
    changes: list[dict[str, str]] = []
    for row in read_jsonl(args.input):
        old = canonical_objects(row)
        new = old
        support: list[str] = []
        if row["Relation"] == "personHasCityOfDeath" and old:
            kept = []
            for obj in old:
                key = normalize_string(obj)
                labels = [label for label, mentions in sources if key in mentions.get(row["SubjectEntity"], set())]
                if len(labels) >= args.min_sources:
                    kept.append(obj)
                support.extend(f"{obj}:{','.join(labels)}" for labels in [labels])
            new = kept
        if new != old:
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": "|".join(old),
                    "new": "|".join(new),
                    "support": "|".join(support),
                }
            )
        rows.append(prediction_row(row, new))

    write_jsonl(args.output, rows)
    change_path = args.output.with_suffix(".changes.tsv")
    with change_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "old", "new", "support"], delimiter="\t")
        writer.writeheader()
        writer.writerows(changes)

    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")
    print(f"Changed rows: {len(changes)}")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
