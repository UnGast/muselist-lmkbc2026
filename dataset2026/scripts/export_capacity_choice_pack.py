#!/usr/bin/env python3
"""Export validation-only capacity candidate-choice prompt packs.

The prompt asks a closed-book model to choose among already predicted capacity
numbers. This is intended as a verifier/disambiguator, not a source of new
numeric facts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, parse_float, read_jsonl, write_jsonl


SYSTEM = (
    "You construct closed-book numeric KB entries for venues. "
    "Choose only from the provided candidate capacity numbers. "
    "Do not use web, retrieval, databases, tools, or external lookup. "
    'Output valid JSON only with schema {"ObjectEntities": ["candidate"]}. '
    "Use an empty array if none of the candidates is likely to be the official or commonly listed capacity."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_candidates(row: dict[str, Any]) -> list[str]:
    out = []
    seen = set()
    for value in canonical_objects(row):
        parsed = parse_float(value)
        if parsed is None or parsed <= 0:
            continue
        normalized = str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else str(parsed)
        if normalized in seen:
            continue
        seen.add(normalized)
        out.append(value)
    return out


def user_prompt(subject: str, candidates: list[str]) -> str:
    return (
        f"SubjectEntity: {subject}\n"
        "Relation: hasCapacity\n"
        "Definition: maximum spectator or event capacity of the exact venue/facility.\n"
        f"Candidate capacity numbers from the current system: {json.dumps(candidates, ensure_ascii=False)}\n"
        "Task:\n"
        "1. Identify the exact venue named by the subject, using location text only for disambiguation.\n"
        "2. Select at most one candidate number that is likely to be the official or commonly listed capacity.\n"
        "3. Return [] if the candidates look like generic guesses, city populations, years, areas, or if you are unsure.\n"
        "4. Do not return any number that is not in the candidate list.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="Limit selected source rows after deterministic baseline order")
    args = parser.parse_args()

    source_rows = read_jsonl(args.input)
    baseline_rows = read_jsonl(args.baseline)
    source_by_key = {key(row): row for row in source_rows}

    requests = []
    selected_rows = []
    for row in baseline_rows:
        if row.get("Relation") != "hasCapacity":
            continue
        if key(row) not in source_by_key:
            continue
        candidates = numeric_candidates(row)
        if len(candidates) < args.min_candidates:
            continue
        selected_rows.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "ObjectEntities": candidates,
            }
        )
        if args.limit and len(selected_rows) > args.limit:
            selected_rows.pop()
            break
        row_index = len(selected_rows)
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-hasCapacity-choice-{row['SubjectEntity']}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": "hasCapacity",
                    "mode": "capacity_candidate_choice",
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "candidate_values": candidates,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user_prompt(row["SubjectEntity"], candidates)},
                    ],
                }
            )

    write_jsonl(args.output, requests)
    selected_path = args.output.with_suffix(".source_rows.jsonl")
    write_jsonl(selected_path, selected_rows)
    manifest = {
        "input": str(args.input),
        "baseline": str(args.baseline),
        "output": str(args.output),
        "source_rows": str(selected_path),
        "mode": "capacity_candidate_choice",
        "relation": "hasCapacity",
        "min_candidates": args.min_candidates,
        "samples": args.samples,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "limit": args.limit,
        "selected_row_count": len(selected_rows),
        "request_count": len(requests),
        "sha256": {
            "output": sha256(args.output),
            "source_rows": sha256(selected_path),
        },
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "requests": len(requests), "source_rows": len(selected_rows)}, indent=2))


if __name__ == "__main__":
    main()
