#!/usr/bin/env python3
"""Export strict award candidate verification prompts for tiny verifier tests."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


def messages(subject: str, candidate: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a conservative closed-book verifier for award recipient lists. "
                "Use only memorized knowledge. Do not search, retrieve, or infer from fame. "
                "Most proposed candidates are intentionally wrong. "
                "Return valid JSON only: {\"valid\": true} or {\"valid\": false}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Award or honor: {subject}\n"
                f"Candidate recipient/winner/member: {candidate}\n\n"
                "Return true only if you specifically know this exact candidate is an official recipient, winner, "
                "laureate, fellow, or honorary member for this exact award/honor. "
                "Return false for nominees, plausible famous people, related people, institutions, albums when the "
                "award expects people, people when the award expects works, and every uncertain case."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="mlx-community/Qwen3-0.6B-4bit")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    requests: list[dict[str, Any]] = []
    for row_index, row in enumerate(read_jsonl(args.predictions), start=1):
        if row["Relation"] != "awardWonBy":
            continue
        for candidate_index, candidate in enumerate(row.get("ObjectEntities", [])):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{candidate_index:03d}-strict-award-{row['SubjectEntity']}-{candidate}",
                    "row_index": row_index,
                    "candidate_index": candidate_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "candidate": candidate,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": messages(row["SubjectEntity"], candidate),
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "prediction_file": str(args.predictions),
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "output": str(args.output),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} strict award verification requests to {args.output}")


if __name__ == "__main__":
    main()
