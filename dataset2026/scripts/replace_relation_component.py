#!/usr/bin/env python3
"""Replace one relation component in a full prediction file, preserving row order."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--component", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base = read_jsonl(args.base)
    component = {(row["SubjectEntity"], row["Relation"]): row for row in read_jsonl(args.component)
                 if row.get("Relation") == args.relation}
    output, replaced = [], 0
    for row in base:
        key = (row["SubjectEntity"], row["Relation"])
        if row.get("Relation") == args.relation and key in component:
            output.append(component[key])
            replaced += 1
        else:
            output.append(row)
    write_jsonl(args.output, output)
    report = {"relation": args.relation, "replaced_rows": replaced, "rows": len(output),
              "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
              "component_sha256": hashlib.sha256(args.component.read_bytes()).hexdigest(),
              "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}
    if args.gold:
        report["scores"] = evaluate_matching_predictions(output, read_jsonl(args.gold))
    args.output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
