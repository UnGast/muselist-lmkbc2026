#!/usr/bin/env python3
"""Export exact prompt retries for responses with no final raw completion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    incomplete = {
        row["request_id"] for row in read_jsonl(args.responses)
        if not str(row.get("raw", "")).strip()
    }
    rows = []
    for row in read_jsonl(args.pack):
        if row["request_id"] not in incomplete:
            continue
        clone = dict(row)
        clone["request_id"] = f'{row["request_id"]}-budget-retry'
        clone["original_request_id"] = row["request_id"]
        clone["max_tokens"] = args.max_tokens
        rows.append(clone)
    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, rows)
    manifest = {
        "purpose": "Exact retry of empty final completions after reasoning exhausted token budget",
        "source_pack_sha256": hashlib.sha256(args.pack.read_bytes()).hexdigest(),
        "source_responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "requests": len(rows),
        "max_tokens": args.max_tokens,
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
