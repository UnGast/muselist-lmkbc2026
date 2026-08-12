#!/usr/bin/env python3
"""Intersect honors acceptance with a minimum independent-family support rule."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import normalize_string, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--honors-audit", type=Path, required=True)
    parser.add_argument("--support-audit", type=Path, required=True)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    support = {
        (row["SubjectEntity"], normalize_string(row["candidate"])): int(row["independent_family_support"])
        for row in read_jsonl(args.support_audit)
    }
    rows = []
    for row in read_jsonl(args.honors_audit):
        clone = dict(row)
        value = support.get((row["SubjectEntity"], normalize_string(row["candidate"])), 0)
        clone["independent_family_support"] = value
        clone["accepted"] = bool(row.get("accepted")) and value >= args.min_support
        rows.append(clone)
    output = args.output_dir / "audit.jsonl"
    write_jsonl(output, rows)
    report = {
        "honors_audit_sha256": hashlib.sha256(args.honors_audit.read_bytes()).hexdigest(),
        "support_audit_sha256": hashlib.sha256(args.support_audit.read_bytes()).hexdigest(),
        "min_support": args.min_support,
        "accepted": sum(row["accepted"] for row in rows),
        "accepted_true": sum(row["accepted"] and row.get("gate_label") for row in rows),
        "accepted_false": sum(row["accepted"] and not row.get("gate_label") for row in rows),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
