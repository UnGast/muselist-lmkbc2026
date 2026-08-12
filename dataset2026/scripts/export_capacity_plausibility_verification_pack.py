#!/usr/bin/env python3
"""Export Qwen0.6 prompts that reject only clearly implausible capacity artifacts."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


def messages(subject: str, candidate: str, all_candidates: list[str]) -> list[dict[str, str]]:
    candidate_list = ", ".join(all_candidates)
    return [
        {
            "role": "system",
            "content": (
                "You are a cautious closed-book plausibility checker for venue capacity values. "
                "Use only memorized knowledge and numeric sanity. Do not search or infer from external sources. "
                "Return valid JSON only: {\"valid\": true} or {\"valid\": false}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                "Relation: hasCapacity\n"
                "Target fact: official or commonly listed spectator/event capacity of the exact venue.\n"
                f"All candidate numbers for this subject: {candidate_list}\n"
                f"Candidate to judge: {candidate}\n\n"
                "Decision rule:\n"
                "- Return false only when the candidate is clearly not a plausible listed capacity for this exact venue, "
                "for example a year, area, population, tiny placeholder, obvious derived companion value, or generic artifact.\n"
                "- If more than one candidate is shown and one appears to be a synthetic percentage/scale variant of another, "
                "prefer the plausible official-looking value and reject the derived-looking companion.\n"
                "- Return true when the value is plausible, when you are unsure, or when rejecting it would risk deleting a real capacity.\n"
                "- Do not explain. Return only the JSON object."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="mlx-community/Qwen3-0.6B-4bit")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args()

    requests: list[dict[str, Any]] = []
    for row_index, row in enumerate(read_jsonl(args.predictions), start=1):
        if row.get("Relation") != "hasCapacity":
            continue
        objects = [str(value) for value in canonical_objects(row)]
        for candidate_index, candidate in enumerate(objects):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{candidate_index:03d}-capacity-plausibility-{row['SubjectEntity']}-{candidate}",
                    "row_index": row_index,
                    "candidate_index": candidate_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "candidate": candidate,
                    "all_candidates": objects,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": messages(row["SubjectEntity"], candidate, objects),
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "prediction_file": str(args.predictions),
        "relation": "hasCapacity",
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "output": str(args.output),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} capacity plausibility requests to {args.output}")


if __name__ == "__main__":
    main()
