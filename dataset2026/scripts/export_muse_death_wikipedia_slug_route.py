#!/usr/bin/env python3
"""Resolve an enwiki biography slug before continuing its death_place field."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"


def digest(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def article_slug(raw: str) -> str:
    try:
        value = str(json.loads(raw).get("article_slug") or "").strip()
    except Exception:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9_()%.,'\-]+", value):
        return ""
    if re.search(r"unknown|placeholder|example|\.\.\.", value, re.I):
        return ""
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--slug-responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    output = []
    if args.input:
        rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "personHasCityOfDeath"][: args.limit or None]
        for row_index, row in enumerate(rows, 1):
            subject = str(row["SubjectEntity"])
            system = (
                "Resolve the exact English Wikipedia biography article identity for this person from internal memory only, "
                "without mentioning their death place, residence, burial place, or any geographic fact. Return JSON only: "
                '{"article_slug":string|null}. Use the exact title slug after /wiki/ with underscores and any real '
                "disambiguator. If no exact dedicated article is specifically remembered, use null. No browsing, tools, "
                "guessed disambiguators, placeholders, or prose."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Exact person: {subject}"}]
            output.append({
                "request_id": f"death-wikislug-{row_index:03d}", "row_index": row_index, "sample_index": 0,
                "SubjectEntity": subject, "Relation": "personHasCityOfDeath", "variant": "wikipedia_slug",
                "model": MODEL, "temperature": 0.0, "max_tokens": 512, "prompt_sha256": digest(messages),
                "messages": messages,
            })
    elif args.slug_responses:
        for row in read_jsonl(args.slug_responses):
            slug = article_slug(raw_content(row))
            if not slug:
                continue
            subject = str(row["SubjectEntity"])
            prefix = f"SOURCE: https://en.wikipedia.org/wiki/{slug}\n{{{{Infobox person\n| name = {subject}\n| death_place = "
            system = (
                "Continue exactly the unfinished raw-wikitext infobox field from internal pretrained memory of the "
                "identified biography. Emit the city or municipality only, or UNKNOWN if that exact article field is not "
                "specifically remembered. Do not emit a hospital, district, region, country, birthplace, residence, burial "
                "place, alternatives, prose, browsing, or tools."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": "Complete only death_place."},
                        {"role": "assistant", "content": prefix}]
            output.append({
                "request_id": row["request_id"].replace("wikislug", "wikivalue"), "row_index": row["row_index"],
                "sample_index": 0, "SubjectEntity": subject, "Relation": "personHasCityOfDeath",
                "variant": "wikipedia_slug_death_place", "article_slug": slug, "assistant_prefill": prefix,
                "model": MODEL, "temperature": 0.0, "max_tokens": 256, "prompt_sha256": digest(messages),
                "messages": messages,
            })
    else:
        raise SystemExit("provide --input or --slug-responses")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"requests": len(output)}, indent=2))


if __name__ == "__main__":
    main()
