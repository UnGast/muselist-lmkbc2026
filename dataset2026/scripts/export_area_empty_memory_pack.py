#!/usr/bin/env python3
"""Export a strict closed-book prompt pack for current empty hasArea rows."""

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
                "You are a closed-book verifier for geographic surface-area facts. "
                "Use only internal knowledge. Output valid JSON only with schema "
                '{"ObjectEntities": ["number"]}. Return an empty list when unsure.'
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                "Relation: hasArea\n"
                "Unit: square kilometers\n"
                "Task: return exactly one commonly listed total surface area for the exact subject.\n"
                "Rules:\n"
                "1. Use square kilometers only; do not convert from a value you only vaguely remember in another unit.\n"
                "2. Do not estimate from maps, type of place, population, coastline, length, elevation, or administrative membership.\n"
                "3. Do not return generic round guesses such as 0.1, 1, 10, 100, 1000, or 2000 unless you specifically remember that exact listed value for this subject.\n"
                "4. For tiny islands, use the land area of the island itself, not lagoon, reef, municipality, or protected-zone area.\n"
                "5. For lakes, use the water surface area of the lake itself, not catchment basin or surrounding district.\n"
                "6. If the subject name is ambiguous or you are not confident enough to be within 5%, return {\"ObjectEntities\": []}.\n"
                "Return JSON only."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "hasArea"]
    requests = []
    for row_index, row in enumerate(rows, start=1):
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-hasArea-{row['SubjectEntity']}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": "hasArea",
                    "mode": "area_empty_strict_memory",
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
        "mode": "area_empty_strict_memory",
        "model": args.model,
        "samples": args.samples,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} requests to {args.output}")


if __name__ == "__main__":
    main()
