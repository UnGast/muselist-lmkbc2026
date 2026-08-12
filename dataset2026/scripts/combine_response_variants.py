#!/usr/bin/env python3
"""Combine parsed response files while namespacing their variant labels."""
from __future__ import annotations

import argparse
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for label, raw_path in args.source:
        for row in read_jsonl(Path(raw_path)):
            copied = dict(row)
            copied["variant"] = f"{label}__{row['variant']}"
            rows.append(copied)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)


if __name__ == "__main__":
    main()
