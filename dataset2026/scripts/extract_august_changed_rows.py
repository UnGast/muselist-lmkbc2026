#!/usr/bin/env python3
"""Extract renamed rows from an August subject-disambiguation split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl
from remap_predictions_to_august_release import build_mapping


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-input", type=Path, required=True)
    parser.add_argument("--new-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    old_rows = read_jsonl(args.old_input)
    new_rows = read_jsonl(args.new_input)
    _, audit = build_mapping(old_rows, new_rows)
    renamed_keys = {
        (item["new"], item["relation"])
        for item in audit
        if item["action"] == "rename"
    }
    selected = [
        row for row in new_rows
        if (row["SubjectEntity"], row["Relation"]) in renamed_keys
    ]
    if len(selected) != len(renamed_keys):
        raise ValueError("Not every renamed row was found in the new input")

    write_jsonl(args.output, selected)
    report = {
        "old_input": str(args.old_input),
        "old_input_sha256": sha256(args.old_input),
        "new_input": str(args.new_input),
        "new_input_sha256": sha256(args.new_input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "rows": len(selected),
        "relations": {
            relation: sum(1 for row in selected if row["Relation"] == relation)
            for relation in sorted({row["Relation"] for row in selected})
        },
        "renames": audit,
    }
    args.output.with_suffix(".report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
