#!/usr/bin/env python3
"""Parse and score exact Wikidata labels from wbsearch source continuations."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import canonical_objects, normalize_string, read_jsonl

LABEL = re.compile(r'"label"\s*:\s*"([^"\\]{2,180})"')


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
    details = []
    for row in read_jsonl(args.responses):
        match = LABEL.search(raw_content(row))
        value = match.group(1).strip() if match else ""
        details.append({"subject": row["SubjectEntity"], "candidate": row["candidate"], "label": value,
                        "is_exact": normalize_string(value) in truth[row["SubjectEntity"]]})
    nonempty = sum(bool(row["label"]) for row in details)
    exact = sum(bool(row["is_exact"]) for row in details)
    precision = exact / nonempty if nonempty else 0.0
    report = {"responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(), "rows": len(details),
              "nonempty": nonempty, "exact": exact, "precision": precision,
              "gate": "scale only if precision >= 0.85 and exact >= 5",
              "passes": precision >= 0.85 and exact >= 5, "details": details}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "details"}, indent=2))


if __name__ == "__main__":
    main()
