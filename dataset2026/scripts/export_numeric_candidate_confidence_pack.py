#!/usr/bin/env python3
"""Export closed-book numeric candidate-confidence prompt packs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def relation_instruction(relation: str) -> str:
    if relation == "hasCapacity":
        return (
            "Find the normal listed spectator/event capacity of the exact venue. "
            "Use an integer string only. Exclude attendance records, field dimensions, city population, "
            "construction cost, opening year, ranges, estimates, commas, and units."
        )
    if relation == "hasArea":
        return (
            "Find the total surface area of the exact country, island, lake, territory, or named place in square kilometers. "
            "Use one numeric string only. Exclude population, coastline length, elevation, administrative parent area, "
            "and nearby larger places."
        )
    raise ValueError(relation)


def messages(subject: str, relation: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book numeric fact verifier. Use only internal knowledge, no web or lookup. "
                "Internally list plausible remembered numeric candidates, reject generic round guesses, then choose a final answer "
                "only if one candidate is clearly remembered. Output valid JSON only with schema "
                '{"Candidates":[{"value":"number","confidence":"low|medium|high","reason":"short"}],"ObjectEntities":["number"]}. '
                "ObjectEntities must contain at most one value and must be empty when no candidate is high confidence."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Task: {relation_instruction(relation)}\n"
                "Decision rule:\n"
                "1. Produce up to three plausible remembered candidates in Candidates.\n"
                "2. Mark high confidence only when you specifically remember the exact value for this exact subject.\n"
                "3. Put exactly one high-confidence value in ObjectEntities, copied from Candidates.\n"
                "4. If candidates are only approximate, generic, or conflicting, return an empty ObjectEntities list."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == args.relation]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, start=1):
        requests.append(
            {
                "request_id": f"{row_index:05d}-000-{args.relation}-{row['SubjectEntity']}",
                "row_index": row_index,
                "sample_index": 0,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": args.relation,
                "mode": "numeric_candidate_confidence",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": messages(row["SubjectEntity"], args.relation),
            }
        )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "model": args.model,
        "relation": args.relation,
        "mode": "numeric_candidate_confidence",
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
