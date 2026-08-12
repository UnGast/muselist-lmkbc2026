#!/usr/bin/env python3
"""Recover source-specific venue record keys, then decode capacity from the key."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"
SOURCES = {
    "stadiumdb": "StadiumDB / Stadiony.net venue record",
    "worldfootball": "worldfootball.net stadium profile",
    "transfermarkt": "Transfermarkt stadium profile",
}


def digest(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def parsed_key(raw: str) -> str:
    try:
        data = json.loads(raw)
    except Exception:
        return ""
    value = str(data.get("record_key") or "").strip()
    if not value or len(value) > 240 or re.search(r"unknown|placeholder|example|\.\.\.", value, re.I):
        return ""
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--key-responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    output = []
    if args.input:
        rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "hasCapacity"][: args.limit or None]
        for row_index, row in enumerate(rows, 1):
            subject = str(row["SubjectEntity"])
            for sample_index, (variant, source) in enumerate(SOURCES.items()):
                system = (
                    "You are a venue-database entity-resolution specialist working from internal memory only. "
                    f"Resolve the exact {source} identifier for the named venue without stating, estimating, or mentioning capacity. "
                    'Return JSON only: {"record_key":string|null,"canonical_venue":string|null,"locality":string|null}. '
                    "record_key must be the concrete source slug, URL path, or stable display-key you specifically remember; "
                    "never invent a numeric ID, placeholder, or example. If not specifically remembered, use null. No browsing or tools."
                )
                messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Exact venue: {subject}"}]
                output.append({
                    "request_id": f"capacity-record-key-{row_index:03d}-{sample_index:02d}-{variant}",
                    "row_index": row_index, "sample_index": sample_index, "SubjectEntity": subject,
                    "Relation": "hasCapacity", "variant": variant, "source": source, "model": MODEL,
                    "temperature": 0.0, "max_tokens": 512, "prompt_sha256": digest(messages), "messages": messages,
                })
    elif args.key_responses:
        for row in read_jsonl(args.key_responses):
            key = parsed_key(raw_content(row))
            if not key:
                continue
            subject = str(row["SubjectEntity"])
            source = str(row["source"])
            prefix = f"{source} DATA EXPORT\nrecord_key\tvenue\tcapacity\n{key}\t{subject}\t"
            system = (
                "Continue the assistant's unfinished one-row venue database export from internal memory only. "
                "Treat the supplied source-specific record key as a tentative memory address and internally verify it. "
                "Emit exactly one base-10 integer for the record's published venue capacity, or UNKNOWN if the key does not "
                "resolve confidently. No commas, prose, estimates, ranges, alternate capacities, browsing, or tools."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": "Complete the final field."},
                        {"role": "assistant", "content": prefix}]
            output.append({
                "request_id": row["request_id"].replace("record-key", "record-value"), "row_index": row["row_index"],
                "sample_index": row["sample_index"], "SubjectEntity": subject, "Relation": "hasCapacity",
                "variant": row["variant"], "source": source, "record_key": key, "assistant_prefill": prefix,
                "model": MODEL, "temperature": 0.0, "max_tokens": 256, "prompt_sha256": digest(messages), "messages": messages,
            })
    else:
        raise SystemExit("provide --input or --key-responses")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"requests": len(output)}, indent=2))


if __name__ == "__main__":
    main()
