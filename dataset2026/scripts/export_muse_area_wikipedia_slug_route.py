#!/usr/bin/env python3
"""Resolve an enwiki article slug before continuing its area field."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"


def prompt_hash(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def parse_slug(raw: str) -> str:
    try:
        value = str(json.loads(raw).get("article_slug") or "").strip()
    except Exception:
        return ""
    valid = re.fullmatch(r"[A-Za-z0-9_()%.,'\-]+", value)
    return value if valid and not re.search(r"unknown|placeholder|\.\.\.", value, re.I) else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--slug-responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    output = []

    if args.input:
        rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "hasArea"]
        rows = rows[: args.limit or None]
        for index, row in enumerate(rows, 1):
            subject = str(row["SubjectEntity"])
            system = (
                "Resolve the exact English Wikipedia article identity for this geographic entity "
                "from internal memory only, without mentioning or estimating its area. Return JSON "
                "only: {\"article_slug\":string|null}. Use the exact title slug after /wiki/ with "
                "underscores. If no exact dedicated article is specifically remembered, use null. "
                "No browsing, tools, guessed disambiguators, placeholders, or prose."
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Exact geographic entity: {subject}"},
            ]
            output.append({
                "request_id": f"area-wikislug-{index:03d}",
                "row_index": index,
                "sample_index": 0,
                "SubjectEntity": subject,
                "Relation": "hasArea",
                "variant": "wikipedia_slug",
                "model": MODEL,
                "temperature": 0.0,
                "max_tokens": 512,
                "prompt_sha256": prompt_hash(messages),
                "messages": messages,
            })
    elif args.slug_responses:
        for row in read_jsonl(args.slug_responses):
            article_slug = parse_slug(raw_content(row))
            if not article_slug:
                continue
            subject = str(row["SubjectEntity"])
            prefix = (
                f"SOURCE: https://en.wikipedia.org/wiki/{article_slug}\n"
                f"{{{{Infobox geographic entity\n| name = {subject}\n| area_km2 = "
            )
            system = (
                "Continue exactly the unfinished raw-wikitext area_km2 field from internal "
                "pretrained memory of the identified article. Emit one nonnegative decimal number "
                "only, or UNKNOWN if that exact article/field is not specifically remembered. The "
                "unit is square kilometres. No commas, prose, ranges, estimates, conversions, "
                "alternate definitions, browsing, or tools."
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": "Complete only the area_km2 field."},
                {"role": "assistant", "content": prefix},
            ]
            output.append({
                "request_id": row["request_id"].replace("wikislug", "wikivalue"),
                "row_index": row["row_index"],
                "sample_index": 0,
                "SubjectEntity": subject,
                "Relation": "hasArea",
                "variant": "wikipedia_slug_area",
                "article_slug": article_slug,
                "assistant_prefill": prefix,
                "model": MODEL,
                "temperature": 0.0,
                "max_tokens": 256,
                "prompt_sha256": prompt_hash(messages),
                "messages": messages,
            })
    else:
        raise SystemExit("provide --input or --slug-responses")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"requests": len(output)}, indent=2))


if __name__ == "__main__":
    main()
