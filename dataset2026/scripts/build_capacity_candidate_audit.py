#!/usr/bin/env python3
"""Build a compact candidate audit from explicitly matched split sources."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


def norm(value: object) -> str:
    try:
        return format(float(str(value).replace(",", "")), ".12g")
    except Exception:
        return str(value).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "hasCapacity"]
    subjects = [r["SubjectEntity"] for r in rows]
    subject_set = set(subjects)
    base = {
        r["SubjectEntity"]: [norm(v) for v in canonical_objects(r)]
        for r in read_jsonl(args.base) if r.get("Relation") == "hasCapacity" and r.get("SubjectEntity") in subject_set
    }
    support: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for source in args.source:
        for row in read_jsonl(source):
            subject = row.get("SubjectEntity")
            if row.get("Relation") != "hasCapacity" or subject not in subject_set:
                continue
            for value in canonical_objects(row):
                support[subject][norm(value)].add(str(source))
    output = []
    for subject in subjects:
        values = set(base.get(subject, [])) | set(support[subject])
        output.append({
            "SubjectEntity": subject, "base": base.get(subject, []), "gold": [],
            "values": [{
                "value": value, "is_base": value in set(base.get(subject, [])), "is_gold": False,
                "mechanism_support": len(support[subject].get(value, set())),
                "family_support": len(support[subject].get(value, set())),
                "view_support": len(support[subject].get(value, set())),
                "families": sorted(support[subject].get(value, set())),
            } for value in sorted(values)],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(f"wrote {len(output)} rows from {len(args.source)} sources to {args.output}")


if __name__ == "__main__":
    main()
