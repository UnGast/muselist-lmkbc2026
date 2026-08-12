#!/usr/bin/env python3
"""Export death-city status-first closed-book prompt packs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def messages(subject: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book biographical verifier. Use only internal knowledge, no web or lookup. "
                "First decide whether the person is living, dead with a known city of death, dead but only a "
                "country/region/institution is known, or unknown. Output valid JSON only. The final answer must "
                'use schema {"Status":"living|dead_city_known|dead_no_city|unknown","ObjectEntities":["city"]}. '
                "ObjectEntities must be empty unless Status is dead_city_known."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                "Relation: personHasCityOfDeath\n"
                "Return exactly one city/town/municipality only when you know the death city from memory. "
                "Do not return countries, regions, hospitals, burial places, residences, workplaces, birthplaces, "
                "or guesses. For living people and uncertain cases, return an empty ObjectEntities list."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31b-it")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=160)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "personHasCityOfDeath"]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, start=1):
        requests.append(
            {
                "request_id": f"{row_index:05d}-000-personHasCityOfDeath-{row['SubjectEntity']}",
                "row_index": row_index,
                "sample_index": 0,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": "personHasCityOfDeath",
                "mode": "deathcity_status_first",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": messages(row["SubjectEntity"]),
            }
        )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "model": args.model,
        "relation": "personHasCityOfDeath",
        "mode": "deathcity_status_first",
        "limit": args.limit,
        "offset": args.offset,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} requests to {args.output}")


if __name__ == "__main__":
    main()
