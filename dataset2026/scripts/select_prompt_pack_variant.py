#!/usr/bin/env python3
"""Deterministically select named variants from a generated prompt pack."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--field", required=True)
    parser.add_argument("--value", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    allowed = set(args.value)
    rows = [row for row in read_jsonl(args.input) if str(row.get(args.field, "")) in allowed]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    report = {
        "input": str(args.input), "field": args.field, "values": sorted(allowed),
        "rows": len(rows), "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
