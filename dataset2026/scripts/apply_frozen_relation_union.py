#!/usr/bin/env python3
"""Union one relation from an alternate prediction file into a preserved base."""
from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, read_jsonl, write_jsonl


def key(row: dict) -> tuple[str, str]:
    return str(row["SubjectEntity"]), str(row["Relation"])


def union(base: list[str], alternate: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in [*base, *alternate]:
        normalized = normalize_string(value)
        if normalized and normalized not in seen:
            seen.add(normalized)
            output.append(value)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--alternate", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    base = read_jsonl(args.base)
    alternate = {key(row): canonical_objects(row) for row in read_jsonl(args.alternate) if row.get("Relation") == args.relation}
    output = deepcopy(base)
    changed = 0
    for row in output:
        row_key = key(row)
        if row.get("Relation") != args.relation or row_key not in alternate:
            continue
        values = union(canonical_objects(row), alternate[row_key])
        if values != canonical_objects(row):
            changed += 1
        row["ObjectEntities"] = values
    output_path = args.output_dir / "predictions.jsonl"
    write_jsonl(output_path, output)
    report = {
        "base": str(args.base),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "alternate": str(args.alternate),
        "alternate_sha256": hashlib.sha256(args.alternate.read_bytes()).hexdigest(),
        "relation": args.relation,
        "policy": "normalized ordered union",
        "changed_rows": changed,
        "rows": len(output),
        "predictions": str(output_path),
        "predictions_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    if args.gold:
        report["scores"] = evaluate_predictions(output, read_jsonl(args.gold))
        report["base_scores"] = evaluate_predictions(base, read_jsonl(args.gold))
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
