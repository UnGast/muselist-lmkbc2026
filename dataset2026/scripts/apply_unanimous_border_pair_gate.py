#!/usr/bin/env python3
"""Append unanimous BORDER pair decisions to a prediction file."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl


RELATION = "countryLandBordersCountry"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(row: dict) -> str | None:
    try:
        value = json.loads(str(row.get("raw", "")).strip())
    except json.JSONDecodeError:
        return None
    answer = value.get("decision") if isinstance(value, dict) else None
    return answer if answer in {"BORDER", "NOT_BORDER"} else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    grouped = defaultdict(list)
    display = {}
    for row in read_jsonl(args.responses):
        pair = (normalize_string(row["SubjectEntity"]), normalize_string(row["ObjectEntity"]))
        grouped[pair].append(parse(row))
        display[pair] = (str(row["SubjectEntity"]), str(row["ObjectEntity"]))

    accepted = {
        pair for pair, decisions in grouped.items()
        if len(decisions) == 3 and all(value == "BORDER" for value in decisions)
    }
    rows = deepcopy(read_jsonl(args.baseline))
    changes = []
    for row in rows:
        if row.get("Relation") != RELATION:
            continue
        subject = normalize_string(row["SubjectEntity"])
        old = canonical_objects(row)
        seen = {normalize_string(value) for value in old}
        additions = [display[pair][1] for pair in sorted(accepted) if pair[0] == subject and pair[1] not in seen]
        if additions:
            row["ObjectEntities"] = old + additions
            changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "additions": additions, "new": row["ObjectEntities"]})

    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "predictions.jsonl"
    changes_path = args.output_dir / "changes.jsonl"
    write_jsonl(output, rows)
    write_jsonl(changes_path, changes)
    report = {
        "policy": "append only exact pair with three strict BORDER decisions",
        "pairs": len(grouped), "accepted_pairs": len(accepted), "changed_rows": len(changes),
        "baseline": str(args.baseline), "responses": str(args.responses),
        "sha256": {"baseline": sha256(args.baseline), "responses": sha256(args.responses), "predictions": sha256(output), "changes": sha256(changes_path)},
    }
    report_path = args.output_dir / "build_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    print(f"report_sha256={sha256(report_path)}")


if __name__ == "__main__":
    main()
