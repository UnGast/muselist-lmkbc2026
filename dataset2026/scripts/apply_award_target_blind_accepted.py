#!/usr/bin/env python3
"""Append target-blind accepted award candidates to a protected award component."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    accepted = {}
    for row in read_jsonl(args.audit):
        if row.get("accepted"):
            accepted.setdefault(row["SubjectEntity"], []).append(row["candidate"])

    base_rows = [row for row in read_jsonl(args.base) if row.get("Relation") == "awardWonBy"]
    rows = []
    additions = []
    for row in base_rows:
        subject = row["SubjectEntity"]
        values = canonical_objects(row)
        seen = {normalize_string(value) for value in values}
        added = []
        for value in accepted.get(subject, []):
            if normalize_string(value) not in seen:
                values.append(value)
                added.append(value)
                seen.add(normalize_string(value))
        additions.append({"SubjectEntity": subject, "added": added})
        rows.append({"SubjectEntity": subject, "Relation": "awardWonBy", "ObjectEntities": values})

    output = args.output_dir / "predictions.jsonl"
    write_jsonl(output, rows)
    write_jsonl(args.output_dir / "additions.jsonl", additions)
    gold = read_jsonl(args.gold)
    report = {
        "base": evaluate_matching_predictions(base_rows, gold)["awardWonBy"],
        "selected": evaluate_matching_predictions(rows, gold)["awardWonBy"],
        "accepted_candidates": sum(len(values) for values in accepted.values()),
        "new_additions": sum(len(row["added"]) for row in additions),
        "changed_rows": sum(bool(row["added"]) for row in additions),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
