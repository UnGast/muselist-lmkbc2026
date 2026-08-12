#!/usr/bin/env python3
"""Measure released-train headroom from duplicate aliases within award predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    gold = {row["SubjectEntity"]: row for row in read_jsonl(args.gold) if row.get("Relation") == "awardWonBy"}
    base = [row for row in read_jsonl(args.predictions) if row.get("Relation") == "awardWonBy"]
    oracle = []
    audit = []
    for row in base:
        subject = row["SubjectEntity"]
        alias_to_group = {}
        for index, group in enumerate(gold[subject].get("ObjectEntities", [])):
            aliases = group if isinstance(group, list) else [group]
            for alias in aliases:
                alias_to_group[normalize_string(str(alias))] = index
        kept = []
        seen_groups = set()
        groups = defaultdict(list)
        for value in canonical_objects(row):
            group = alias_to_group.get(normalize_string(value))
            if group is not None:
                groups[group].append(value)
            if group is not None and group in seen_groups:
                continue
            kept.append(value)
            if group is not None:
                seen_groups.add(group)
        duplicates = [values for values in groups.values() if len(values) > 1]
        audit.append({"SubjectEntity": subject, "duplicate_groups": duplicates, "removed": sum(len(x) - 1 for x in duplicates)})
        oracle.append({"SubjectEntity": subject, "Relation": "awardWonBy", "ObjectEntities": kept})
    output = args.output_dir / "oracle_dedup.predictions.jsonl"
    write_jsonl(output, oracle)
    write_jsonl(args.output_dir / "audit.jsonl", audit)
    report = {
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "base": evaluate_matching_predictions(base, list(gold.values()))["awardWonBy"],
        "oracle_dedup": evaluate_matching_predictions(oracle, list(gold.values()))["awardWonBy"],
        "duplicate_groups": sum(len(row["duplicate_groups"]) for row in audit),
        "removed_alias_strings": sum(row["removed"] for row in audit),
        "rows_changed": sum(row["removed"] > 0 for row in audit),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "status": "diagnostic upper bound only; gold aliases are not deployable inputs",
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
