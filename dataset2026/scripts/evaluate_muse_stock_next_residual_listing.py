#!/usr/bin/env python3
"""Evaluate the predeclared 2-of-3 iterative residual-listing policy."""

from __future__ import annotations

import argparse
import hashlib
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
    args.output_dir.mkdir(parents=True, exist_ok=False)

    base_rows = [
        row for row in read_jsonl(args.base)
        if row.get("Relation") == "companyTradesAtStockExchange"
    ]
    base = {row["SubjectEntity"]: canonical_objects(row) for row in base_rows}
    votes = defaultdict(Counter)
    views = defaultdict(dict)
    for row in read_jsonl(args.responses):
        excluded = {normalize_string(value) for value in row.get("excluded_exchanges", [])}
        values = [
            value for value in parse_object_list(raw_content(row))[:1]
            if normalize_string(value) not in excluded
        ]
        views[row["SubjectEntity"]][row["variant"]] = values
        for value in values:
            votes[row["SubjectEntity"]][value] += 1

    rows = []
    for row in base_rows:
        subject = row["SubjectEntity"]
        values = list(base[subject])
        normalized = {normalize_string(value) for value in values}
        for value, support in votes[subject].most_common():
            if support >= 2 and normalize_string(value) not in normalized:
                values.append(value)
                normalized.add(normalize_string(value))
        rows.append({
            "SubjectEntity": subject,
            "Relation": "companyTradesAtStockExchange",
            "ObjectEntities": values,
        })

    output = args.output_dir / "support2.predictions.jsonl"
    write_jsonl(output, rows)
    write_jsonl(args.output_dir / "audit.jsonl", [
        {
            "SubjectEntity": row["SubjectEntity"],
            "base": base[row["SubjectEntity"]],
            "views": views[row["SubjectEntity"]],
            "votes": dict(votes[row["SubjectEntity"]]),
        }
        for row in base_rows
    ])
    gold = read_jsonl(args.gold)
    report = {
        "policy": "append normalized exchange returned by at least 2 of 3 residual surfaces",
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "base": evaluate_matching_predictions(base_rows, gold)["companyTradesAtStockExchange"],
        "selected": evaluate_matching_predictions(rows, gold)["companyTradesAtStockExchange"],
        "changes": sum(
            set(canonical_objects(row)) != set(base[row["SubjectEntity"]]) for row in rows
        ),
        "predictions": str(output),
        "predictions_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
