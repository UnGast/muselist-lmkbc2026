#!/usr/bin/env python3
"""Replace covered prediction rows by key while preserving official input order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--overrides", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = {key(row): row for row in read_jsonl(args.baseline)}
    overrides = {key(row): row for row in read_jsonl(args.overrides)}
    input_rows = read_jsonl(args.input)
    input_keys = {key(row) for row in input_rows}
    unexpected = sorted(set(overrides) - input_keys)
    if unexpected:
        raise ValueError(f"Override keys absent from input: {unexpected}")

    output_rows = []
    changes = []
    for input_row in input_rows:
        row_key = key(input_row)
        if row_key not in baseline:
            raise ValueError(f"Baseline lacks input key: {row_key}")
        old = canonical_objects(baseline[row_key])
        source = overrides.get(row_key, baseline[row_key])
        new = canonical_objects(source)
        output_rows.append(
            {
                "SubjectEntity": row_key[0],
                "Relation": row_key[1],
                "ObjectEntities": new,
            }
        )
        if old != new:
            changes.append(
                {
                    "SubjectEntity": row_key[0],
                    "Relation": row_key[1],
                    "old": old,
                    "new": new,
                }
            )

    write_jsonl(args.output, output_rows)
    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "overrides": str(args.overrides),
        "overrides_sha256": sha256(args.overrides),
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "rows": len(output_rows),
        "override_rows": len(overrides),
        "changed_rows": len(changes),
        "changes": changes,
    }
    if args.gold:
        report["metrics"] = evaluate_matching_predictions(output_rows, read_jsonl(args.gold))
    report_path = args.output.with_suffix(".replacement_report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
