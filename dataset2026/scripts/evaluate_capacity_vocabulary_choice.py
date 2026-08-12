#!/usr/bin/env python3
"""Parse and evaluate constrained capacity-vocabulary responses."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import RELATION_TYPE, evaluate_per_sr_pair, macro_average_per_relation
from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parsed_choice(row: dict[str, Any]) -> str | None:
    match = re.search(r"\{.*?\}", raw_content(row), re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    choice = str(payload.get("capacity", "")).replace(",", "").strip()
    candidates = {str(value).replace(",", "").strip() for value in row.get("candidate_values", [])}
    return choice if choice in candidates else None


def make_row(subject: str, value: str | None) -> dict[str, Any]:
    return {
        "SubjectEntity": subject,
        "Relation": "hasCapacity",
        "ObjectEntities": [value] if value else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    responses = read_jsonl(args.responses)
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    votes: dict[str, list[str]] = defaultdict(list)
    parse_errors = []
    for row in responses:
        mode = str(row["mode"])
        choice = parsed_choice(row)
        if choice is None:
            parse_errors.append(row.get("request_id"))
        by_mode[mode].append(make_row(str(row["SubjectEntity"]), choice))
        if choice is not None:
            votes[str(row["SubjectEntity"])].append(choice)

    subjects = list(dict.fromkeys(str(row["SubjectEntity"]) for row in responses))
    majority_rows = []
    union_rows = []
    for subject in subjects:
        counts = Counter(votes.get(subject, []))
        if counts:
            max_count = max(counts.values())
            top = sorted((value for value, count in counts.items() if count == max_count), key=float)
            majority_rows.append(make_row(subject, top[0]))
            union_rows.append({"SubjectEntity": subject, "Relation": "hasCapacity", "ObjectEntities": sorted(counts, key=float)})
        else:
            majority_rows.append(make_row(subject, None))
            union_rows.append(make_row(subject, None))
    by_mode["majority_tiebreak_low"] = majority_rows
    by_mode["unique_union"] = union_rows

    gold_by_key = {(row["SubjectEntity"], row["Relation"]): row for row in read_jsonl(args.gold)}
    gold = [gold_by_key[(subject, "hasCapacity")] for subject in subjects]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policies = {}
    for mode, rows in sorted(by_mode.items()):
        path = args.output_dir / f"{mode}.predictions.jsonl"
        write_jsonl(path, rows)
        scores = evaluate_per_sr_pair(rows, gold, RELATION_TYPE)
        policies[mode] = {
            "predictions": str(path),
            "predictions_sha256": sha256(path),
            "summary": macro_average_per_relation(scores),
        }

    report = {
        "purpose": "Train-only constrained capacity-vocabulary gate.",
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "gold_sha256": sha256(args.gold),
        "response_rows": len(responses),
        "target_rows": len(subjects),
        "parse_error_count": len(parse_errors),
        "parse_error_request_ids": parse_errors,
        "policies": policies,
    }
    report_path = args.output_dir / "capacity_vocabulary_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
