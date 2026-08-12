#!/usr/bin/env python3
"""Evaluate decoded secondary-listing codes as additions to a stock component."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    normalize_string,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_rows = [
        row for row in read_jsonl(args.base)
        if row.get("Relation") == "companyTradesAtStockExchange"
    ]
    base = {row["SubjectEntity"]: canonical_objects(row) for row in base_rows}
    # Count support by source surface, never multiple codes from the same surface.
    surface_values: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    audit = []
    for row in read_jsonl(args.responses):
        values = parse_object_list(raw_content(row))[:1]
        excluded = normalize_string(row.get("excluded_exchange", ""))
        values = [value for value in values if normalize_string(value) != excluded]
        for value in values:
            surface_values[row["SubjectEntity"]][row["variant"]].add(value)
        audit.append({
            "SubjectEntity": row["SubjectEntity"],
            "variant": row["variant"],
            "listing_code": row.get("listing_code"),
            "decoded": values,
        })

    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for subject, surfaces in surface_values.items():
        for values in surfaces.values():
            for value in values:
                votes[subject][value] += 1

    gold_rows = list(read_jsonl(args.gold))
    report = {
        "base": evaluate_matching_predictions(base_rows, gold_rows)["companyTradesAtStockExchange"],
        "policies": {},
    }
    for minimum in (1, 2, 3):
        rows = []
        for row in base_rows:
            subject = row["SubjectEntity"]
            values = list(base[subject])
            normalized = {normalize_string(value) for value in values}
            for value, support in votes[subject].most_common():
                if support >= minimum and normalize_string(value) not in normalized:
                    values.append(value)
                    normalized.add(normalize_string(value))
            rows.append({
                "SubjectEntity": subject,
                "Relation": "companyTradesAtStockExchange",
                "ObjectEntities": values,
            })
        path = args.output_dir / f"union_min{minimum}.predictions.jsonl"
        write_jsonl(path, rows)
        report["policies"][str(minimum)] = {
            "score": evaluate_matching_predictions(rows, gold_rows)["companyTradesAtStockExchange"],
            "changes": sum(
                set(canonical_objects(row)) != set(base[row["SubjectEntity"]]) for row in rows
            ),
            "predictions": str(path),
        }
    write_jsonl(args.output_dir / "decode_audit.jsonl", audit)
    write_jsonl(args.output_dir / "vote_audit.jsonl", [
        {
            "SubjectEntity": row["SubjectEntity"],
            "base": base[row["SubjectEntity"]],
            "surface_values": {
                key: sorted(values)
                for key, values in surface_values[row["SubjectEntity"]].items()
            },
            "votes": dict(votes[row["SubjectEntity"]]),
        }
        for row in base_rows
    ])
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
