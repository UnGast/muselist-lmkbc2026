#!/usr/bin/env python3
"""Remap saved predictions to the subject-disambiguation dataset release."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def by_relation(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["Relation"]].append(row)
    return grouped


def build_mapping(
    old_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]]
) -> tuple[dict[tuple[str, str], tuple[str, str]], list[dict[str, Any]]]:
    old_groups = by_relation(old_rows)
    new_groups = by_relation(new_rows)
    mapping = {}
    audit = []
    if set(old_groups) != set(new_groups):
        raise ValueError("Relation sets differ between releases")

    for relation in sorted(old_groups):
        old = old_groups[relation]
        new = new_groups[relation]
        matcher = difflib.SequenceMatcher(
            a=[row["SubjectEntity"] for row in old],
            b=[row["SubjectEntity"] for row in new],
            autojunk=False,
        )
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            old_span = old[i1:i2]
            new_span = new[j1:j2]
            if tag in {"equal", "replace"}:
                if len(old_span) != len(new_span):
                    raise ValueError(
                        f"Ambiguous {relation} {tag}: old[{i1}:{i2}] vs new[{j1}:{j2}]"
                    )
                for old_row, new_row in zip(old_span, new_span, strict=True):
                    old_key = (old_row["SubjectEntity"], relation)
                    new_key = (new_row["SubjectEntity"], relation)
                    mapping[old_key] = new_key
                    if old_key != new_key:
                        audit.append({"action": "rename", "old": old_key[0], "new": new_key[0], "relation": relation})
            elif tag == "delete":
                for old_row in old_span:
                    audit.append({"action": "remove", "old": old_row["SubjectEntity"], "relation": relation})
            elif tag == "insert":
                raise ValueError(f"New unmatched rows in {relation}: {[row['SubjectEntity'] for row in new_span]}")
    return mapping, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--old-input", type=Path, required=True)
    parser.add_argument("--new-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    old_rows = read_jsonl(args.old_input)
    new_rows = read_jsonl(args.new_input)
    predictions = read_jsonl(args.predictions)
    prediction_by_key = {
        (row["SubjectEntity"], row["Relation"]): canonical_objects(row) for row in predictions
    }
    mapping, audit = build_mapping(old_rows, new_rows)
    reverse_mapping = {new_key: old_key for old_key, new_key in mapping.items()}

    remapped = []
    for new_row in new_rows:
        new_key = (new_row["SubjectEntity"], new_row["Relation"])
        old_key = reverse_mapping.get(new_key)
        if old_key is None or old_key not in prediction_by_key:
            raise ValueError(f"No saved prediction maps to {new_key}")
        remapped.append(
            {
                "SubjectEntity": new_key[0],
                "Relation": new_key[1],
                "ObjectEntities": prediction_by_key[old_key],
            }
        )

    write_jsonl(args.output, remapped)
    report = {
        "predictions": str(args.predictions),
        "predictions_sha256": sha256(args.predictions),
        "old_input": str(args.old_input),
        "old_input_sha256": sha256(args.old_input),
        "new_input": str(args.new_input),
        "new_input_sha256": sha256(args.new_input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "old_rows": len(old_rows),
        "new_rows": len(new_rows),
        "output_rows": len(remapped),
        "changes": audit,
    }
    report_path = args.output.with_suffix(".remap_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
