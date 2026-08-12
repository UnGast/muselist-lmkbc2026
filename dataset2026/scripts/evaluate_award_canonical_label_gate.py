#!/usr/bin/env python3
"""Evaluate evaluator-exact labels after canonicalization."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import canonical_objects, normalize_string, read_jsonl


def label(row: dict) -> str:
    try:
        value = json.loads(raw_content(row)).get("canonical_label")
    except (json.JSONDecodeError, TypeError, AttributeError):
        return ""
    return str(value or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    truth = {
        row["SubjectEntity"]: {normalize_string(value) for value in canonical_objects(row)}
        for row in read_jsonl(args.gold) if row.get("Relation") == "awardWonBy"
    }
    rows = read_jsonl(args.responses)
    exact = 0
    changed_to_exact = 0
    nonempty = 0
    details = []
    for row in rows:
        value = label(row)
        if value:
            nonempty += 1
        is_exact = normalize_string(value) in truth[row["SubjectEntity"]]
        was_exact = normalize_string(str(row["candidate"])) in truth[row["SubjectEntity"]]
        exact += is_exact
        changed_to_exact += is_exact and not was_exact
        details.append({"subject": row["SubjectEntity"], "candidate": row["candidate"], "canonical_label": value,
                        "was_exact": was_exact, "is_exact": is_exact})
    precision = exact / nonempty if nonempty else 0.0
    report = {
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "rows": len(rows), "nonempty": nonempty, "exact": exact, "precision": precision,
        "changed_to_exact": changed_to_exact,
        "gate": "scale only if exact precision >= 0.85 and at least 5 previously nonexact labels become exact",
        "passes": precision >= 0.85 and changed_to_exact >= 5,
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, indent=2))


if __name__ == "__main__":
    main()
