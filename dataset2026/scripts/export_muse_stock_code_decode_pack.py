#!/usr/bin/env python3
"""Parse recalled listing codes and export company-blind exchange decoding calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def listing_codes(text: str) -> list[str]:
    values: list[str] = []
    try:
        payload = json.loads(text)
        raw_values = payload.get("ListingCodes", []) if isinstance(payload, dict) else []
        if isinstance(raw_values, list):
            values = [str(value).strip() for value in raw_values]
    except (json.JSONDecodeError, TypeError):
        match = re.search(r'"ListingCodes"\s*:\s*\[(.*?)\]', text, re.DOTALL)
        if match:
            values = re.findall(r'"([^"\n]{1,80})"', match.group(1))
    clean = []
    for value in values:
        value = value.strip().strip("`")
        if value and len(value) <= 80 and re.search(r"[A-Za-z0-9]", value) and value not in clean:
            clean.append(value)
    return clean[:3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()

    requests = []
    for row in read_jsonl(args.responses):
        for code_index, code in enumerate(listing_codes(raw_content(row))):
            system = (
                "Decode the exchange component of a quoted security listing code using internal knowledge only. "
                "You do not know the company and must not infer it. Return valid JSON only as "
                '{"ObjectEntities":["canonical stock exchange"]}, or an empty list if the code does not identify '
                "a specific exchange. No prose, alternatives, browsing, or tools."
            )
            user = f"Listing code only: {code}"
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            request = dict(row)
            request.update({
                "request_id": f"{row['request_id']}-decode-{code_index}",
                "source_request_id": row["request_id"],
                "code_index": code_index,
                "listing_code": code,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 512,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(messages, sort_keys=True).encode()
                ).hexdigest(),
                "messages": messages,
            })
            requests.append(request)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Company-blind decode of recalled secondary listing codes",
        "responses": str(args.responses),
        "output": str(args.output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "source_responses": sum(1 for _ in read_jsonl(args.responses)),
        "requests": len(requests),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
