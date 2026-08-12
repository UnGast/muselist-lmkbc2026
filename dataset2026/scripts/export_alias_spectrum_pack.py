#!/usr/bin/env python3
"""Export identity-only alias-spectrum refinement prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_answer_from_resolution_pack import parse_identity
from lmkbc_utils import read_jsonl, write_jsonl


SYSTEM = """You resolve geographic entity names using only internal model knowledge.
Do not answer the downstream relation. Do not use tools, web search, retrieval, or external sources.
Return valid JSON only with this schema:
{"canonical_english_name":"", "native_or_local_name":"", "alternate_english_name":"", "entity_type":"", "location":"", "identity_confidence":"high|medium|low"}
The three names must denote the exact same entity and should be distinct when genuinely remembered. Use empty strings rather than inventing a translation, transliteration, historical name, or identity."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("identity_responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    requests = []
    for row in read_jsonl(args.identity_responses):
        if row.get("Relation") != "hasArea":
            raise SystemExit(f"Expected hasArea, found {row.get('Relation')}")
        subject = str(row["SubjectEntity"])
        first_identity = parse_identity(str(row.get("raw", "")))
        requests.append(
            {
                "request_id": row["request_id"],
                "row_index": row["row_index"],
                "sample_index": 0,
                "SubjectEntity": subject,
                "Relation": "hasArea",
                "mode": "area_identity_alias_spectrum_only",
                "first_identity_record": first_identity,
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Original SubjectEntity: {subject}\n"
                            "Downstream relation (do not answer it): hasArea\n"
                            f"Tentative first identity record: {json.dumps(first_identity, ensure_ascii=False, sort_keys=True)}\n\n"
                            "Verify the exact geographic identity, then return its canonical English name, a native or "
                            "local-language name, and another established English/transliterated/historical name when "
                            "specifically remembered. Keep fields empty when no distinct name is known. JSON only."
                        ),
                    },
                ],
            }
        )

    write_jsonl(args.output, requests)
    manifest = {
        "identity_responses": str(args.identity_responses),
        "output": str(args.output),
        "relation": "hasArea",
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "guardrail": "Identity and alias refinement only; the target area is not requested or supplied.",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests to {args.output}")


if __name__ == "__main__":
    main()
