#!/usr/bin/env python3
"""Export strict capacity companion-verifier prompts for multi-candidate rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, parse_float, read_jsonl, write_jsonl


SYSTEM = (
    "You are a strict closed-book verifier for venue capacity candidate lists. "
    "Use only memorized knowledge and numeric pattern sanity. Do not use web, retrieval, databases, tools, or lookup. "
    'Return valid JSON only with schema {"keep": ["candidate"], "drop": ["candidate"]}. '
    "Every returned value must be copied exactly from the candidate list."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_candidates(row: dict[str, Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in canonical_objects(row):
        parsed = parse_float(value)
        if parsed is None or parsed <= 0:
            continue
        norm = str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else f"{parsed:.8g}"
        if norm in seen:
            continue
        seen.add(norm)
        out.append(value)
    return out


def prompt(subject: str, candidates: list[str]) -> str:
    return (
        f"SubjectEntity: {subject}\n"
        "Relation: hasCapacity\n"
        "Target fact: official or commonly listed spectator/event capacity of the exact venue/facility.\n"
        f"Candidate capacity numbers: {json.dumps(candidates, ensure_ascii=False)}\n\n"
        "Decision rule:\n"
        "- Put a candidate in drop only if it is clearly a synthetic companion, wrong-unit artifact, population/year/area, "
        "or much less likely than another candidate for this exact venue.\n"
        "- Common synthetic companions include values that are exactly 80%, 50%, 40%, 25%, 4/3, or 5x of a rounder listed-looking value, "
        "but do not drop a value solely because it has a ratio; keep it if it may be a real alternate capacity.\n"
        "- If two candidates are plausible venue capacities and you are unsure, keep both.\n"
        "- Do not add new numbers. Do not explain.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--model", default="mlx-community/Qwen3-14B-4bit")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()

    source_keys = {key(row) for row in read_jsonl(args.input)}
    requests: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    for row in read_jsonl(args.baseline):
        if row.get("Relation") != "hasCapacity" or key(row) not in source_keys:
            continue
        candidates = numeric_candidates(row)
        if len(candidates) < args.min_candidates:
            continue
        source_rows.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": "hasCapacity",
                "ObjectEntities": candidates,
            }
        )
        row_index = len(source_rows)
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-capacity-companion-{row['SubjectEntity']}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": "hasCapacity",
                    "mode": "capacity_companion_verifier",
                    "candidate_values": candidates,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt(row["SubjectEntity"], candidates)},
                    ],
                }
            )

    write_jsonl(args.output, requests)
    source_path = args.output.with_suffix(".source_rows.jsonl")
    write_jsonl(source_path, source_rows)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "input": str(args.input),
        "baseline": str(args.baseline),
        "output": str(args.output),
        "source_rows": str(source_path),
        "mode": "capacity_companion_verifier",
        "relation": "hasCapacity",
        "min_candidates": args.min_candidates,
        "samples": args.samples,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "selected_row_count": len(source_rows),
        "request_count": len(requests),
        "sha256": {
            "output": sha256(args.output),
            "source_rows": sha256(source_path),
        },
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "requests": len(requests), "source_rows": len(source_rows)}, indent=2))


if __name__ == "__main__":
    main()
