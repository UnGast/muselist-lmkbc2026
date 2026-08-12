#!/usr/bin/env python3
"""Evaluate predeclared decade-partition award policies on released train."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from import_award_year_anchored import extract
from import_responses_final_json import raw_content
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, prediction_row, read_jsonl, write_jsonl


def union(*groups: list[str]) -> list[str]:
    seen: set[str] = set()
    values: list[str] = []
    for value in (item for group in groups for item in group):
        key = normalize_string(value)
        if key and key not in seen:
            seen.add(key)
            values.append(value)
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base = {(str(row["SubjectEntity"]), str(row["Relation"])): canonical_objects(row) for row in read_jsonl(args.base)}
    grouped: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    for row in read_jsonl(args.responses):
        grouped[(str(row["SubjectEntity"]), str(row["Relation"]))].append(extract(raw_content(row)))

    policies: dict[str, list[dict[str, object]]] = defaultdict(list)
    audit = []
    for key, frames in sorted(grouped.items()):
        counts: Counter[str] = Counter()
        display: dict[str, str] = {}
        for frame in frames:
            for value in union(frame):
                norm = normalize_string(value)
                counts[norm] += 1
                display.setdefault(norm, value)
        decade_union = [display[norm] for norm, _ in counts.most_common()]
        support2 = [display[norm] for norm, count in counts.most_common() if count >= 2]
        variants = {
            "decade_union": decade_union,
            "decade_support2": support2,
            "base_plus_decade_union": union(base.get(key, []), decade_union),
            "base_plus_decade_support2": union(base.get(key, []), support2),
        }
        for name, values in variants.items():
            policies[name].append(prediction_row({"SubjectEntity": key[0], "Relation": key[1]}, values))
        audit.append({"SubjectEntity": key[0], "frames": len(frames), "unique": len(decade_union), "support2": len(support2)})

    report = {"purpose": "Predeclared train-only decade award gate.", "policies": {}, "rows": audit}
    gold = read_jsonl(args.gold)
    for name, rows in sorted(policies.items()):
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        report["policies"][name] = evaluate_matching_predictions(rows, gold)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
