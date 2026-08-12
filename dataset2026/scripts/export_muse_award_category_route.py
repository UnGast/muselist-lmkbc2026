#!/usr/bin/env python3
"""Resolve an enwiki recipient category, then continue its API member payload."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"
CATEGORY = re.compile(r"Category:[A-Za-z0-9_()&,.+'\-–]+")


def category_name(raw: str) -> str:
    try:
        value = str(json.loads(raw).get("recipient_category") or "").strip()
    except (json.JSONDecodeError, AttributeError):
        return ""
    return value if CATEGORY.fullmatch(value) and not re.search(r"unknown|example|placeholder", value, re.I) else ""


def request(row: dict, request_id: str, variant: str, messages: list[dict[str, str]], max_tokens: int) -> dict:
    return {
        "request_id": request_id,
        "row_index": row["row_index"],
        "sample_index": 0,
        "SubjectEntity": row["SubjectEntity"],
        "Relation": "awardWonBy",
        "variant": variant,
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "messages": messages,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--category-responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    output = []

    if args.input:
        rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "awardWonBy"][: args.limit or None]
        for index, row in enumerate(rows, 1):
            item = {**row, "row_index": index}
            system = (
                "Recall the exact English Wikipedia category, if one exists, whose members are direct recipients "
                "of this exact award. Work only from internal pretrained memory. Do not name recipients. Return "
                'JSON only: {"recipient_category":"Category:Exact_title"} or '
                '{"recipient_category":null}. Do not invent a merely plausible category, browse, or use tools.'
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Exact award: {row['SubjectEntity']}"}]
            output.append(request(item, f"award-category-{index:03d}", "wikipedia_recipient_category", messages, 1536))
    elif args.category_responses:
        for row in read_jsonl(args.category_responses):
            category = category_name(raw_content(row))
            if not category:
                continue
            item = {**row, "row_index": row["row_index"]}
            prefix = (
                "GET https://en.wikipedia.org/w/api.php?action=query&list=categorymembers&cmlimit=max&format=json&cmtitle="
                f"{category.replace(' ', '_')}\n"
                '{"batchcomplete":"","query":{"categorymembers":['
            )
            system = (
                "Continue the unfinished MediaWiki categorymembers API response from internal pretrained memory "
                "of the exact category. Emit only compact JSON member objects with pageid, ns, and exact title, "
                "separated by commas, then close the array/object. Include only specifically remembered category "
                "members. Never add people by general knowledge, infer likely winners, browse, or use tools."
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": "Continue the cached API payload only."},
                {"role": "assistant", "content": prefix},
            ]
            req = request(item, row["request_id"].replace("category", "categorymembers"), "wikipedia_categorymembers", messages, 8192)
            req["recipient_category"] = category
            req["assistant_prefill"] = prefix
            output.append(req)
    else:
        raise SystemExit("provide --input or --category-responses")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"requests": len(output)}, indent=2))


if __name__ == "__main__":
    main()
