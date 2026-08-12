#!/usr/bin/env python3
"""Export numeric candidate-choice prompt packs for current predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, parse_float, read_jsonl, write_jsonl


SYSTEM_BY_RELATION = {
    "hasArea": (
        "You construct closed-book geographic KB entries. Choose only from the provided candidate area numbers. "
        "The unit is square kilometers. Do not use web, retrieval, databases, tools, or external lookup. "
        'Output valid JSON only with schema {"ObjectEntities": ["candidate"]}. '
        "Use an empty array if none of the candidates is likely correct."
    ),
    "hasCapacity": (
        "You construct closed-book numeric KB entries for venues. Choose only from the provided candidate capacity numbers. "
        "Do not use web, retrieval, databases, tools, or external lookup. "
        'Output valid JSON only with schema {"ObjectEntities": ["candidate"]}. '
        "Use an empty array if none of the candidates is likely to be the official or commonly listed capacity."
    ),
}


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
        normalized = str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else f"{parsed:.8g}"
        if normalized in seen:
            continue
        seen.add(normalized)
        out.append(str(value))
    return out


def user_prompt(subject: str, relation: str, candidates: list[str]) -> str:
    if relation == "hasArea":
        definition = "surface area of the exact geographic entity in square kilometers."
        guidance = (
            "Identify the exact island, lake, territory, country, or other geographic entity named by the subject. "
            "Ignore population, coastline length, elevation, administrative parent area, or nearby larger places."
        )
        label = "Candidate area numbers from the current system"
    elif relation == "hasCapacity":
        definition = "maximum spectator or event capacity of the exact venue/facility."
        guidance = (
            "Identify the exact venue named by the subject, using location text only for disambiguation. "
            "Ignore city population, attendance records, years, areas, construction costs, or nearby larger venues."
        )
        label = "Candidate capacity numbers from the current system"
    else:
        raise ValueError(relation)
    return (
        f"SubjectEntity: {subject}\n"
        f"Relation: {relation}\n"
        f"Definition: {definition}\n"
        f"{label}: {json.dumps(candidates, ensure_ascii=False)}\n"
        "Task:\n"
        f"1. {guidance}\n"
        "2. Select at most one candidate number that is likely correct.\n"
        "3. Return [] if the candidates look like generic guesses or if you are unsure.\n"
        "4. Do not return any number that is not in the candidate list.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    source_rows = read_jsonl(args.input)
    baseline_rows = read_jsonl(args.baseline)
    source_by_key = {key(row): row for row in source_rows}

    requests = []
    selected_rows = []
    for row in baseline_rows:
        if row.get("Relation") != args.relation or key(row) not in source_by_key:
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
        row_index = len(selected_rows)
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-{args.relation}-choice-{row['SubjectEntity']}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": args.relation,
                    "mode": "numeric_candidate_choice",
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "candidate_values": candidates,
                    "messages": [
                        {"role": "system", "content": SYSTEM_BY_RELATION[args.relation]},
                        {"role": "user", "content": user_prompt(row["SubjectEntity"], args.relation, candidates)},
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
        "mode": "numeric_candidate_choice",
        "relation": args.relation,
        "min_candidates": args.min_candidates,
        "samples": args.samples,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "selected_row_count": len(selected_rows),
        "request_count": len(requests),
        "sha256": {"output": sha256(args.output), "source_rows": sha256(selected_path)},
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "requests": len(requests), "source_rows": len(selected_rows)}, indent=2))


if __name__ == "__main__":
    main()
