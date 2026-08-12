#!/usr/bin/env python3
"""Concatenate JSONL files while optionally enforcing unique request IDs."""

from __future__ import annotations

import argparse
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-duplicate-request-ids", action="store_true")
    args = parser.parse_args()

    rows = [row for path in args.inputs for row in read_jsonl(path)]
    if not args.allow_duplicate_request_ids:
        request_ids = [str(row["request_id"]) for row in rows]
        duplicates = len(request_ids) - len(set(request_ids))
        if duplicates:
            raise SystemExit(f"Refusing to merge {duplicates} duplicate request IDs")
    write_jsonl(args.output, rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
