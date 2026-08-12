#!/usr/bin/env python3
"""Evaluate fixed support selectors for isolated reverse death-city evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


def verdict(text: str) -> str:
    match = re.search(r'\b(supported|rejected|unknown)\b', text.lower())
    return match.group(1) if match else "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    votes: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    audit = []
    for row in read_jsonl(args.responses):
        key = (str(row["SubjectEntity"]), str(row["candidate"]))
        value = verdict(raw_content(row))
        votes[key][str(row["view"])] = value
        audit.append({"SubjectEntity": key[0], "candidate": key[1], "view": row["view"], "verdict": value})

    base = list(read_jsonl(args.base))
    gold = list(read_jsonl(args.gold))
    subjects = [str(row["SubjectEntity"]) for row in base if row.get("Relation") == "personHasCityOfDeath"]
    policies = {}
    for minimum in (1, 2, 3):
        selected: dict[str, list[str]] = defaultdict(list)
        for (subject, candidate), view_votes in votes.items():
            if sum(value == "supported" for value in view_votes.values()) >= minimum:
                selected[subject].append(candidate)
        # Single-valued relation: abstain on support ties rather than choose post hoc.
        unique = {subject: values[0] for subject, values in selected.items() if len(values) == 1}
        standalone = [
            {"SubjectEntity": subject, "Relation": "personHasCityOfDeath", "ObjectEntities": [unique[subject]] if subject in unique else []}
            for subject in subjects
        ]
        fallback = []
        for row in base:
            copy = dict(row)
            if row.get("Relation") == "personHasCityOfDeath" and not row.get("ObjectEntities") and str(row["SubjectEntity"]) in unique:
                copy["ObjectEntities"] = [unique[str(row["SubjectEntity"])]]
            fallback.append(copy)
        for mode, rows in (("standalone", standalone), ("fallback_empty", fallback)):
            path = args.output_dir / f"support_{minimum}_{mode}.predictions.jsonl"
            write_jsonl(path, rows)
            score = evaluate_matching_predictions(rows, gold)["personHasCityOfDeath"]
            policies[f"support_{minimum}_{mode}"] = {
                "macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
                "macro_recall": score["macro-r"], "empty": score["#empty preds"],
                "selected_unique": len(unique), "ambiguous_ties": sum(len(v) > 1 for v in selected.values()),
                "predictions": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    write_jsonl(args.output_dir / "audit.jsonl", audit)
    report = {
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "candidate_pairs": len(votes), "policies": policies,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
