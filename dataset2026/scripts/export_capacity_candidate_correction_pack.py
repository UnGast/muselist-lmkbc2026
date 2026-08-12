#!/usr/bin/env python3
"""Export closed-book capacity correction prompts from an existing candidate.

The prompt asks the model to keep an existing candidate capacity unless it
strongly remembers a more precise listed capacity for the exact venue. It does
not provide labels, web evidence, or retrieved context.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, canonical_objects, read_jsonl, write_jsonl


RELATION = "hasCapacity"


def prediction_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[str]]:
    return {(row["SubjectEntity"], row["Relation"]): canonical_objects(row) for row in rows}


def messages(subject: str, candidate: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are correcting closed-book venue capacity KB entries. "
                "Use only memorized facts about the exact named venue; do not browse, retrieve, infer from city size, "
                "or estimate from venue type. Return valid JSON only: {\"ObjectEntities\":[\"12345\"]} or "
                "{\"ObjectEntities\":[]}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                "Relation: hasCapacity\n"
                f"Candidate capacity from another system: {candidate}\n\n"
                "Task:\n"
                "1. Identify the exact venue or facility named by SubjectEntity; location words only disambiguate.\n"
                "2. If the candidate is a remembered listed/official/standard spectator capacity for this exact venue, "
                "return the candidate as a single integer string.\n"
                "3. If you strongly remember a different listed capacity that is more likely correct within 5% tolerance, "
                "return that corrected integer string instead.\n"
                "4. Do not output generic defaults, attendance records, temporary event layouts, city population, floor area, "
                "field dimensions, opening years, costs, postal codes, coordinates, ranges, commas, units, or explanations.\n"
                "5. If the venue or capacity is not remembered well enough, return {\"ObjectEntities\":[]} rather than guessing.\n"
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--model", default="")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()

    candidates = prediction_index(read_jsonl(args.candidate))
    rows = [row for row in read_jsonl(args.input) if row["Relation"] == RELATION]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, start=1):
        objects = candidates.get((row["SubjectEntity"], RELATION), [])
        if not objects:
            continue
        candidate = str(objects[0]).strip()
        if not candidate:
            continue
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-{RELATION}-{row['SubjectEntity']}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": RELATION,
                    "mode": "capacity_candidate_correction",
                    "candidate_capacity": candidate,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": messages(row["SubjectEntity"], candidate),
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "candidate": str(args.candidate),
        "mode": "capacity_candidate_correction",
        "samples": args.samples,
        "limit": args.limit,
        "offset": args.offset,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "output": str(args.output),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} requests to {args.output}")


if __name__ == "__main__":
    main()
