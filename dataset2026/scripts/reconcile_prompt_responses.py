#!/usr/bin/env python3
"""Build retry packs and canonically reconcile prompt-pack response attempts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_response(row: dict[str, Any]) -> bool:
    return not row.get("error") and bool(raw_content(row).strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--retry-response", type=Path, action="append", default=[])
    parser.add_argument("--retry-pack-output", type=Path, required=True)
    parser.add_argument("--merged-output", type=Path)
    parser.add_argument(
        "--fill-missing-empty",
        action="store_true",
        help="After all retries, replace unresolved responses with a recorded empty prediction.",
    )
    args = parser.parse_args()

    requests = read_jsonl(args.pack)
    request_ids = [str(row["request_id"]) for row in requests]
    if len(request_ids) != len(set(request_ids)):
        raise SystemExit("Prompt pack contains duplicate request IDs")
    request_by_id = {str(row["request_id"]): row for row in requests}

    responses: dict[str, dict[str, Any]] = {}
    attempt_paths = [args.primary, *args.retry_response]
    for path in attempt_paths:
        for row in read_jsonl(path):
            request_id = str(row.get("request_id", ""))
            if request_id in request_by_id and valid_response(row):
                responses[request_id] = row

    missing_ids = [request_id for request_id in request_ids if request_id not in responses]
    write_jsonl(args.retry_pack_output, [request_by_id[request_id] for request_id in missing_ids])
    unresolved_after_attempts = list(missing_ids)

    filled_empty_ids: list[str] = []
    if args.fill_missing_empty:
        for request_id in missing_ids:
            request = request_by_id[request_id]
            responses[request_id] = {
                "request_id": request_id,
                "row_index": request.get("row_index"),
                "sample_index": request.get("sample_index"),
                "SubjectEntity": request.get("SubjectEntity"),
                "Relation": request.get("Relation"),
                "mode": request.get("mode"),
                "model": request.get("model"),
                "raw": '{"ObjectEntities": []}',
                "synthetic_terminal_empty": True,
                "synthetic_reason": "No valid final content after all recorded attempts",
            }
            filled_empty_ids.append(request_id)
        missing_ids = []

    report = {
        "pack": str(args.pack),
        "pack_sha256": sha256(args.pack),
        "attempts": [
            {"path": str(path), "sha256": sha256(path), "rows": len(read_jsonl(path))}
            for path in attempt_paths
        ],
        "request_count": len(requests),
        "valid_response_count": len(responses),
        "filled_terminal_empty_count": len(filled_empty_ids),
        "filled_terminal_empty_request_ids": filled_empty_ids,
        "retry_count": len(unresolved_after_attempts),
        "retry_pack": str(args.retry_pack_output),
        "retry_pack_sha256": sha256(args.retry_pack_output),
    }

    if args.merged_output:
        if missing_ids:
            raise SystemExit(f"Cannot merge: {len(missing_ids)} requests still lack valid responses")
        write_jsonl(args.merged_output, [responses[request_id] for request_id in request_ids])
        report["merged_output"] = str(args.merged_output)
        report["merged_output_sha256"] = sha256(args.merged_output)

    report_path = args.retry_pack_output.with_suffix(".reconciliation.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
