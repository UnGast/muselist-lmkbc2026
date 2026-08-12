#!/usr/bin/env python3
"""Export strict numeric verifier prompts for capacity and area candidates."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from lmkbc_utils import read_jsonl, write_jsonl


RELATION_TEXT = {
    "hasCapacity": (
        "official or commonly listed spectator capacity of the exact venue. "
        "The answer is a number of seats/people, not attendance, area, year, or population."
    ),
    "hasArea": (
        "total surface area in square kilometers of the exact geographic entity. "
        "The answer is area, not population, coastline length, elevation, or area of a containing region."
    ),
}


def messages(subject: str, relation: str, candidate: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a conservative closed-book verifier for numeric KB entries. "
                "Use only memorized knowledge. Do not search, retrieve, estimate, or infer from venue type. "
                "Most proposed numbers are intentionally wrong. "
                "Return valid JSON only: {\"valid\": true} or {\"valid\": false}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Target fact: {RELATION_TEXT[relation]}\n"
                f"Candidate number: {candidate}\n\n"
                "Return true only if you specifically know this exact number is correct for this exact subject, "
                "or is within about 5 percent of the memorized official/listed value. "
                "Return false for every uncertain case, generic rounded guess, nearby but different venue, "
                "record attendance, population, construction year, or any number you cannot specifically verify."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=sorted(RELATION_TEXT), required=True)
    parser.add_argument("--model", default="mlx-community/Qwen3-0.6B-4bit")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args()

    requests: list[dict[str, Any]] = []
    for row_index, row in enumerate(read_jsonl(args.predictions), start=1):
        if row["Relation"] != args.relation:
            continue
        for candidate_index, candidate in enumerate(row.get("ObjectEntities", [])):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{candidate_index:03d}-strict-numeric-{args.relation}-{row['SubjectEntity']}-{candidate}",
                    "row_index": row_index,
                    "candidate_index": candidate_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "candidate": candidate,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": messages(row["SubjectEntity"], args.relation, str(candidate)),
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "prediction_file": str(args.predictions),
        "relation": args.relation,
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "output": str(args.output),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} strict numeric verification requests to {args.output}")


if __name__ == "__main__":
    main()
