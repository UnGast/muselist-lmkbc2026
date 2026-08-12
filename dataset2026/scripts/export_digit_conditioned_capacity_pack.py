#!/usr/bin/env python3
"""Export digit-conditioned closed-book capacity recall prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


BUCKETS = {
    "digits_12": "1 or 2",
    "digits_34": "3 or 4",
    "digits_56": "5 or 6",
    "digits_789": "7, 8, or 9",
}


def messages(subject: str, bucket: str) -> list[dict[str, str]]:
    allowed = BUCKETS[bucket]
    system = (
        "You recover exact venue capacities from internal model memory only. No tools, browsing, retrieval, external "
        "facts, estimation, or generic round-number guessing. This is a constrained memory branch: return a value "
        f"only if the exact remembered maximum published capacity begins with {allowed}. If the remembered answer "
        "starts with another digit, or no exact value is remembered, return an empty list. "
        'Output JSON only as {"ObjectEntities":["integer"]}; one integer or empty. No commas, units, or prose.'
    )
    user = (
        f"SubjectEntity: {subject}\nRelation: hasCapacity\n"
        "Definition: maximum published spectator/event capacity of this exact venue.\n"
        f"Leading-digit branch: {allowed}. Recall the exact value, apply the branch constraint, and return JSON only."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "hasCapacity"][args.offset:]
    if args.limit:
        rows = rows[: args.limit]
    requests = []
    for row_index, row in enumerate(rows, start=1 + args.offset):
        for sample_index, bucket in enumerate(BUCKETS):
            requests.append({
                "request_id": f"digit-{row_index:03d}-{bucket}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": "hasCapacity",
                "mode": "digit_conditioned_capacity",
                "digit_bucket": bucket,
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": messages(str(row["SubjectEntity"]), bucket),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Train-only digit-conditioned branching to surface capacity memories outside the ordinary prompt trajectory.",
        "input": str(args.input),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "buckets": BUCKETS,
        "subject_count": len(rows),
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
