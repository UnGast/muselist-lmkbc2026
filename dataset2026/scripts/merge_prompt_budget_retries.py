#!/usr/bin/env python3
"""Merge prompt retries, replacing only empty original final completions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--retries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    retry_by_original = {
        row["original_request_id"]: row for row in read_jsonl(args.retries)
    }
    output = []
    replaced = 0
    for row in read_jsonl(args.responses):
        if str(row.get("raw", "")).strip() or row["request_id"] not in retry_by_original:
            output.append(row)
            continue
        retry = dict(retry_by_original[row["request_id"]])
        retry["retry_request_id"] = retry["request_id"]
        retry["request_id"] = row["request_id"]
        retry["budget_retry_used"] = True
        output.append(retry)
        replaced += 1
    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, output)
    report = {
        "original_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "retries_sha256": hashlib.sha256(args.retries.read_bytes()).hexdigest(),
        "rows": len(output),
        "replaced": replaced,
        "remaining_empty": sum(not str(row.get("raw", "")).strip() for row in output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
