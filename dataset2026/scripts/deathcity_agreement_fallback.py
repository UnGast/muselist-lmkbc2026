#!/usr/bin/env python3
"""Apply death-city fallbacks supported by saved response agreement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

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


def parse_label_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=PATH")
    label, path = value.split("=", 1)
    return label, Path(path)


def source_candidates(path: Path) -> dict[str, list[str]]:
    by_subject: dict[str, list[str]] = defaultdict(list)
    for row in read_jsonl(path):
        if row.get("Relation") != "personHasCityOfDeath":
            continue
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(row.get("raw", ""))
        for item in parsed:
            text = str(item).strip()
            if text:
                by_subject[row["SubjectEntity"]].append(text)
    return by_subject


def supported_candidates(
    subject: str,
    sources: dict[str, dict[str, list[str]]],
    min_sources: int,
    min_votes: int,
) -> list[str]:
    per_value_sources: dict[str, set[str]] = defaultdict(set)
    per_value_votes: Counter[str] = Counter()
    display: dict[str, str] = {}
    for label, by_subject in sources.items():
        for value in by_subject.get(subject, []):
            key = normalize_string(value)
            if not key:
                continue
            per_value_sources[key].add(label)
            per_value_votes[key] += 1
            display.setdefault(key, value)
    kept = [
        key
        for key in per_value_votes
        if len(per_value_sources[key]) >= min_sources and per_value_votes[key] >= min_votes
    ]
    kept.sort(key=lambda key: (-len(per_value_sources[key]), -per_value_votes[key], display[key]))
    return [display[key] for key in kept]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--source", type=parse_label_path, action="append", required=True)
    parser.add_argument("--min-sources", type=int, default=1)
    parser.add_argument("--min-votes", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=["fallback_empty", "replace_empty_or_current", "replace_all"],
        default="fallback_empty",
    )
    parser.add_argument("--max-candidates", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = {label: source_candidates(path) for label, path in args.source}
    rows = []
    changes = []
    for row in read_jsonl(args.input):
        old = canonical_objects(row)
        new = old
        candidates = []
        if row["Relation"] == "personHasCityOfDeath":
            candidates = supported_candidates(row["SubjectEntity"], sources, args.min_sources, args.min_votes)
            if args.max_candidates:
                candidates = candidates[: args.max_candidates]
            if args.mode == "replace_all":
                new = candidates
            elif args.mode == "replace_empty_or_current":
                new = candidates or old
            elif not old and candidates:
                new = candidates
        if new != old:
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": "|".join(old),
                    "new": "|".join(new),
                    "candidates": "|".join(candidates),
                }
            )
        rows.append(prediction_row(row, new))

    write_jsonl(args.output, rows)
    args.output.with_suffix(".changes.tsv").parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".changes.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "old", "new", "candidates"], delimiter="\t")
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
