#!/usr/bin/env python3
"""Replace one relation in a full prediction file while preserving row order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--component", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.baseline)
    component = {
        (str(row["SubjectEntity"]), str(row["Relation"])): canonical_objects(row)
        for row in read_jsonl(args.component)
        if row.get("Relation") == args.relation
    }
    expected = {
        (str(row["SubjectEntity"]), str(row["Relation"]))
        for row in rows if row.get("Relation") == args.relation
    }
    if set(component) != expected:
        raise SystemExit(
            f"Component coverage mismatch: missing={len(expected-set(component))}, unexpected={len(set(component)-expected)}"
        )
    changed = 0
    for row in rows:
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        if key not in component:
            continue
        values = component[key]
        if canonical_objects(row) != values:
            changed += 1
        row["ObjectEntities"] = values
    write_jsonl(args.output, rows)
    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "component": str(args.component),
        "component_sha256": hashlib.sha256(args.component.read_bytes()).hexdigest(),
        "relation": args.relation,
        "covered_rows": len(component),
        "changed_rows": changed,
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    report_path = args.output.with_suffix(".replacement_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
