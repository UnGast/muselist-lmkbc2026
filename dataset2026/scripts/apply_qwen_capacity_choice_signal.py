#!/usr/bin/env python3
"""Apply the fixed Qwen3-0.6B capacity-choice anti-signal.

The only supported rule is the validation-fixed probe:
when Qwen chooses the first listed capacity candidate, drop that chosen value
from the current capacity list. This script is intended for leaderboard probes,
not safe-default promotion.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl
from sweep_capacity_choice_policy import key, numeric_key, parse_response_choices


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_changes(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "old", "choice", "new", "reason"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def first_choices(responses: Path) -> dict[tuple[str, str], str]:
    selected = {}
    for row in read_jsonl(responses):
        choices = parse_response_choices(row)
        if choices:
            selected[(row["SubjectEntity"], row["Relation"])] = choices[0]
    return selected


def write_zip(jsonl_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, arcname="submission.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--changes", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    rows = deepcopy(read_jsonl(args.baseline))
    choices = first_choices(args.responses)
    changes = []
    for row in rows:
        if row.get("Relation") != "hasCapacity":
            continue
        row_key = key(row)
        choice = choices.get(row_key)
        if not choice:
            continue
        old = canonical_objects(row)
        if not old or numeric_key(choice) != numeric_key(old[0]):
            continue
        new = [value for value in old if numeric_key(value) != numeric_key(choice)]
        if not new or new == old:
            continue
        row["ObjectEntities"] = new
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "old": "|".join(old),
                "choice": choice,
                "new": "|".join(new),
                "reason": "qwen_choice_is_first_drop_selected",
            }
        )

    write_jsonl(args.output, rows)
    changes_path = args.changes or args.output.with_suffix(".changes.tsv")
    write_changes(changes_path, changes)
    zip_path = args.zip
    if zip_path:
        write_zip(args.output, zip_path)

    report = {
        "baseline": str(args.baseline),
        "responses": str(args.responses),
        "output": str(args.output),
        "changes": str(changes_path),
        "zip": str(zip_path) if zip_path else "",
        "rule": "if Qwen3-0.6B capacity choice equals the first current capacity value, drop that chosen value",
        "changed_rows": len(changes),
        "sha256": {
            "baseline": sha256(args.baseline),
            "responses": sha256(args.responses),
            "output": sha256(args.output),
            "changes": sha256(changes_path),
            **({"zip": sha256(zip_path)} if zip_path else {}),
        },
    }
    report_path = args.report or args.output.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "changed_rows": len(changes), "sha256": report["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
