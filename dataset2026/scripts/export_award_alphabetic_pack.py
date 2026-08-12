#!/usr/bin/env python3
"""Export closed-book award-recipient prompts partitioned by name initial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


PARTITIONS = [
    ("A-H", "A, B, C, D, E, F, G, or H"),
    ("I-P", "I, J, K, L, M, N, O, or P"),
    ("Q-Z", "Q, R, S, T, U, V, W, X, Y, or Z"),
]

SYSTEM = """You are a closed-book knowledge-base construction system.
Use only internal model knowledge. Do not use web search, retrieval, tools, external corpora, or knowledge-base lookup.
Return valid JSON only with this schema: {"ObjectEntities": ["recipient 1", "recipient 2"]}.
Return an empty array if no qualifying recipient is specifically remembered. Do not explain."""


def prompt(award: str, partition: str, letters: str) -> str:
    return f"""SubjectEntity: {award}
Relation: awardWonBy
Alphabetic partition: {partition}

List recipients of the exact award whose commonly written recipient name begins with {letters}.
For a person's name, partition by the first letter of the full commonly written name, not by surname.
Include organizations only if they directly received this exact award and their name begins in the partition.
Do not include nominees, presenters, related-award recipients, predecessor/successor award recipients, explanatory text, years, or categories.
Prefer precision: include only recipients you specifically remember. Use canonical concise names and do not duplicate aliases.
JSON only."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row["Relation"] == "awardWonBy"]
    requests = []
    for row_index, row in enumerate(rows, start=1):
        for sample_index, (partition, letters) in enumerate(PARTITIONS):
            subject = row["SubjectEntity"]
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-awardWonBy-{subject}-{partition}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": subject,
                    "Relation": "awardWonBy",
                    "mode": "award_alphabetic_partition",
                    "partition": partition,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt(subject, partition, letters)},
                    ],
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "partitions": [partition for partition, _ in PARTITIONS],
        "award_rows": len(rows),
        "request_count": len(requests),
        "aggregation": "union across the three disjoint first-name-initial partitions (min_count=1)",
        "guardrail": "Released train only; closed-book; no tools, retrieval, external facts, fine-tuning, or extra model.",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests for {len(rows)} awards to {args.output}")


if __name__ == "__main__":
    main()
