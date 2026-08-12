#!/usr/bin/env python3
"""Evaluate a fixed 2-of-3 verified company/listing-code addition rule."""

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


def verified(text: str) -> bool:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False
    return isinstance(payload, dict) and payload.get("Verified") is True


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
    votes = defaultdict(Counter)
    audit = []
    for row in read_jsonl(args.responses):
        raw = raw_content(row)
        values = parse_object_list(raw)[:1] if verified(raw) else []
        excluded = normalize_string(row.get("excluded_exchange", ""))
        values = [value for value in values if normalize_string(value) != excluded]
        for value in values:
            votes[(row["SubjectEntity"], row["listing_code"])][value] += 1
        audit.append({
            "SubjectEntity": row["SubjectEntity"],
            "listing_code": row["listing_code"],
            "variant": row["variant"],
            "verified_values": values,
            "raw": raw,
        })

    accepted = defaultdict(list)
    pair_audit = []
    for (subject, code), counts in votes.items():
        values = [value for value, count in counts.most_common() if count >= 2]
        accepted[subject].extend(values)
        pair_audit.append({
            "SubjectEntity": subject,
            "listing_code": code,
            "votes": dict(counts),
            "accepted": values,
        })

    rows = []
    for row in base_rows:
        subject = row["SubjectEntity"]
        values = list(base[subject])
        normalized = {normalize_string(value) for value in values}
        for value in accepted[subject]:
            if normalize_string(value) not in normalized:
                values.append(value)
                normalized.add(normalize_string(value))
        rows.append({
            "SubjectEntity": subject,
            "Relation": "companyTradesAtStockExchange",
            "ObjectEntities": values,
        })

    output = args.output_dir / "verified_support2.predictions.jsonl"
    write_jsonl(output, rows)
    write_jsonl(args.output_dir / "response_audit.jsonl", audit)
    write_jsonl(args.output_dir / "pair_audit.jsonl", pair_audit)
    report = {
        "policy": "append exchange only when at least 2 of 3 independent validators affirm the exact company-code pair and agree on exchange",
        "base": evaluate_matching_predictions(base_rows, read_jsonl(args.gold))["companyTradesAtStockExchange"],
        "selected": evaluate_matching_predictions(rows, read_jsonl(args.gold))["companyTradesAtStockExchange"],
        "changes": sum(
            set(canonical_objects(row)) != set(base[row["SubjectEntity"]]) for row in rows
        ),
        "predictions": str(output),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
