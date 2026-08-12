#!/usr/bin/env python3
"""Export candidate verification prompts for second-stage precision filtering."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl
from run_chat_experiment import RELATION_INSTRUCTIONS


def verification_messages(subject: str, relation: str, candidate: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book verifier for knowledge-base construction. "
                "Use only internal knowledge. Do not search or retrieve. "
                "Output valid JSON only with schema {\"valid\": true} or {\"valid\": false}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Relation definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Candidate object: {candidate}\n"
                "Is the candidate object a correct object for this exact subject-relation pair?"
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    requests = []
    for row_index, row in enumerate(rows, start=1):
        for candidate_index, candidate in enumerate(row.get("ObjectEntities", [])):
            request_id = f"{row_index:05d}-{candidate_index:03d}-{row['Relation']}-{row['SubjectEntity']}-{candidate}"
            requests.append({
                "request_id": request_id,
                "row_index": row_index,
                "candidate_index": candidate_index,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "candidate": candidate,
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": verification_messages(row["SubjectEntity"], row["Relation"], candidate),
            })

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-verify"
    output = args.output or ROOT / "runs" / "verification_packs" / f"{run_id}.jsonl"
    write_jsonl(output, requests)
    manifest = {
        "prediction_file": str(args.predictions),
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "output": str(output),
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} verification requests to {output}")


if __name__ == "__main__":
    main()

