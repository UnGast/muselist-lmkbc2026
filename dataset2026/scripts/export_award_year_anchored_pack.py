#!/usr/bin/env python3
"""Export same-model award prompts that require recipient-year evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


PASSES = [
    "Recall from a chronological official-winners list.",
    "Recall only recipient-year pairs for which both fields are specifically remembered.",
    "Independently reconstruct a precise recipient-year list and omit every doubtful pair.",
]

SYSTEM = """You are a closed-book knowledge-base construction system.
Use only internal model knowledge. Do not use tools, web search, retrieval, external corpora, or knowledge-base lookup.
Return valid JSON only with this schema:
{"Candidates":[{"recipient":"canonical recipient name","year":2000}]}
Use an empty Candidates array when no exact recipient-year pair is remembered. Do not explain."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row["Relation"] == "awardWonBy"]
    requests = []
    for row_index, row in enumerate(rows, start=1):
        subject = row["SubjectEntity"]
        for sample_index, pass_instruction in enumerate(PASSES):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-awardWonBy-{subject}-year-anchor",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": subject,
                    "Relation": "awardWonBy",
                    "mode": "award_year_anchored",
                    "pass_instruction": pass_instruction,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {
                            "role": "user",
                            "content": f"""SubjectEntity: {subject}
Relation: awardWonBy

{pass_instruction}
Return up to 50 entities that directly received this exact award, paired with the year in which they received it.
Include people, organizations, teams, or works only when that entity is the direct recipient.
Exclude nominees, presenters, committee members, related awards, predecessor/successor awards, and pairs with an uncertain year.
Use a four-digit integer year. Use canonical concise recipient names. Do not duplicate recipients.
JSON only.""",
                        },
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
        "passes": PASSES,
        "award_rows": len(rows),
        "request_count": len(requests),
        "guardrail": "Released train only; recipient years come only from same-model memory and are discarded after candidate extraction.",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests for {len(rows)} awards to {args.output}")


if __name__ == "__main__":
    main()
