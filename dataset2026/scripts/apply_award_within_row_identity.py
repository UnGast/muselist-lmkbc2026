#!/usr/bin/env python3
"""Apply full-row duplicate identity groups and evaluate on released train."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, load_official_evaluator, read_jsonl, write_jsonl


def payload(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    response_by_subject = {row["SubjectEntity"]: row for row in read_jsonl(args.responses)}
    base = [row for row in read_jsonl(args.base) if row.get("Relation") == "awardWonBy"]
    output_rows = []
    changes = []
    invalid_groups = []
    for row in base:
        values = canonical_objects(row)
        parsed = payload(str(response_by_subject.get(row["SubjectEntity"], {}).get("raw", "")))
        groups = parsed.get("duplicate_index_groups", [])
        drop = set()
        valid = []
        if isinstance(groups, list):
            for group in groups:
                if not isinstance(group, list):
                    continue
                indices = sorted({value for value in group if isinstance(value, int) and 0 <= value < len(values)})
                if len(indices) < 2:
                    invalid_groups.append({"SubjectEntity": row["SubjectEntity"], "group": group})
                    continue
                valid.append(indices)
                drop.update(indices[1:])
        selected = [value for index, value in enumerate(values) if index not in drop]
        if drop:
            changes.append({
                "SubjectEntity": row["SubjectEntity"],
                "groups": valid,
                "removed": [values[index] for index in sorted(drop)],
            })
        output_rows.append({"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy", "ObjectEntities": selected})
    output = args.output_dir / "predictions.jsonl"
    write_jsonl(output, output_rows)
    write_jsonl(args.output_dir / "changes.jsonl", changes)
    gold = [row for row in read_jsonl(args.gold) if row.get("Relation") == "awardWonBy"]
    base_score = evaluate_matching_predictions(base, gold)["awardWonBy"]
    selected_score = evaluate_matching_predictions(output_rows, gold)["awardWonBy"]
    evaluator = load_official_evaluator()
    gold_by_subject = {row["SubjectEntity"]: row for row in gold}
    per_subject = []
    for base_row, selected_row in zip(base, output_rows):
        gold_row = gold_by_subject[base_row["SubjectEntity"]]
        old = evaluator.evaluate_per_sr_pair([base_row], [gold_row], evaluator.RELATION_TYPE)[0]["f1"]
        new = evaluator.evaluate_per_sr_pair([selected_row], [gold_row], evaluator.RELATION_TYPE)[0]["f1"]
        per_subject.append({"SubjectEntity": base_row["SubjectEntity"], "base_f1": old, "selected_f1": new, "delta": new-old})
    report = {
        "base": base_score,
        "selected": selected_score,
        "changed_rows": len(changes),
        "removed": sum(len(row["removed"]) for row in changes),
        "invalid_groups": invalid_groups,
        "per_subject": per_subject,
        "passes": selected_score["macro-f1"] > base_score["macro-f1"] and all(row["delta"] >= 0 for row in per_subject),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
