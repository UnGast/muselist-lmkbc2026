#!/usr/bin/env python3
"""Export a closed-book subject identity-resolution prompt pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


SYSTEM = """You resolve knowledge-base subject names using only internal model knowledge.
Do not answer the requested relation. Do not use tools, web search, retrieval, or external sources.
Return valid JSON only with this schema:
{"canonical_name":"", "entity_type":"", "location":"", "aliases":[], "identity_confidence":"high|medium|low"}
Use empty strings and an empty alias list when uncertain. Never invent an identity to make the name look familiar."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relations", default="hasCapacity")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    allowed = {value.strip() for value in args.relations.split(",") if value.strip()}
    rows = [row for row in read_jsonl(args.input) if row["Relation"] in allowed]
    rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, start=1 + args.offset):
        subject = row["SubjectEntity"]
        relation = row["Relation"]
        requests.append(
            {
                "request_id": f"{row_index:05d}-000-{relation}-{subject}",
                "row_index": row_index,
                "sample_index": 0,
                "SubjectEntity": subject,
                "Relation": relation,
                "mode": "entity_resolution_only",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"SubjectEntity: {subject}\n"
                            f"Downstream relation (do not answer it): {relation}\n"
                            "Resolve the exact subject into its canonical identity, entity type, "
                            "disambiguating location, and genuinely remembered aliases. JSON only."
                        ),
                    },
                ],
            }
        )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "relations": sorted(allowed),
        "limit": args.limit,
        "offset": args.offset,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "guardrail": "Identity resolution only; no relation answer, tools, web, retrieval, or external facts.",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests to {args.output}")


if __name__ == "__main__":
    main()
