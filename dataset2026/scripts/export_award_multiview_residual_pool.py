#!/usr/bin/env python3
"""Build a residual award candidate pool from explicitly named prediction views."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--view", action="append", type=Path, required=True)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = {
        row["SubjectEntity"]: canonical_objects(row)
        for row in read_jsonl(args.base) if row.get("Relation") == "awardWonBy"
    }
    values = defaultdict(lambda: defaultdict(lambda: {"value": "", "views": set()}))
    for view_index, path in enumerate(args.view):
        for row in read_jsonl(path):
            if row.get("Relation") != "awardWonBy":
                continue
            subject = row["SubjectEntity"]
            for value in canonical_objects(row):
                norm = normalize_string(value)
                values[subject][norm]["value"] = value
                values[subject][norm]["views"].add(view_index)
    output = []
    for subject, candidates in values.items():
        base_norm = {normalize_string(value) for value in base.get(subject, [])}
        for norm, data in candidates.items():
            support = len(data["views"])
            if norm in base_norm or support < args.min_support:
                continue
            output.append({
                "SubjectEntity": subject,
                "candidate": data["value"],
                "kind": "unknown",
                "source_support": support,
                "view_indices": sorted(data["views"]),
            })
    output.sort(key=lambda row: (row["SubjectEntity"], normalize_string(row["candidate"])))
    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, output)
    manifest = {
        "purpose": "Frozen multiview residual candidate pool",
        "base": str(args.base),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "views": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in args.view],
        "min_support": args.min_support,
        "candidates": len(output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
