#!/usr/bin/env python3
"""Filter current award predictions by agreement with saved award prompt outputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


def parse_label_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=PATH")
    label, path = value.split("=", 1)
    return label, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--source", type=parse_label_path, action="append", required=True)
    parser.add_argument("--min-sources", type=int, default=1)
    parser.add_argument("--min-votes", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=["filter_keep_empty", "filter_fallback_original"],
        default="filter_fallback_original",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_values: dict[str, dict[str, dict[str, int]]] = {}
    for label, path in args.source:
        by_subject: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for row in read_jsonl(path):
            if row.get("Relation") != "awardWonBy":
                continue
            for item in parse_object_list(row.get("raw", "")):
                key = normalize_string(item)
                if key:
                    by_subject[row["SubjectEntity"]][key] += 1
        source_values[label] = by_subject

    rows = deepcopy(read_jsonl(args.input))
    changed = []
    for row in rows:
        if row["Relation"] != "awardWonBy":
            continue
        old = canonical_objects(row)
        kept = []
        for item in old:
            key = normalize_string(item)
            source_count = 0
            vote_count = 0
            for values_by_subject in source_values.values():
                votes = values_by_subject.get(row["SubjectEntity"], {}).get(key, 0)
                if votes:
                    source_count += 1
                    vote_count += votes
            if source_count >= args.min_sources and vote_count >= args.min_votes:
                kept.append(item)
        if args.mode == "filter_fallback_original" and not kept:
            kept = old
        if kept != old:
            changed.append({"SubjectEntity": row["SubjectEntity"], "old": old, "new": kept})
        row["ObjectEntities"] = kept

    write_jsonl(args.output, rows)
    args.output.with_suffix(".changes.json").write_text(json.dumps(changed, indent=2, ensure_ascii=False) + "\n")
    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(summary["*** All Relations ***"], indent=2))
        print(json.dumps(summary["awardWonBy"], indent=2))
    print(f"Wrote {args.output}")
    print(f"Changed {len(changed)} awardWonBy rows")


if __name__ == "__main__":
    main()
