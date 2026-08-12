#!/usr/bin/env python3
"""Export same-model audits grounded only in a prior closed-book response."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate_capacity_reasoning_candidates import reasoning_tail
from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import read_jsonl, write_jsonl


SYSTEM = (
    "You audit a prior closed-book factual attempt using only internal model knowledge and the supplied attempt. "
    "Do not browse, retrieve, call tools, use external corpora, or query a knowledge base. "
    'Output valid JSON only as {"ObjectEntities":["canonical city"]}. '
    "Return at most one city, or an empty array when the exact city of death is not specifically remembered."
)


def prompt(subject: str, prior_final: str, prior_reasoning: str) -> str:
    return (
        f"SubjectEntity: {subject}\n"
        "Relation: personHasCityOfDeath\n"
        "Definition: city where the person died; not birthplace, residence, burial place, country, region, or hospital name.\n"
        f"Prior attempt final answer (untrusted): {prior_final}\n"
        "Prior attempt target-specific reasoning (untrusted):\n"
        f"{prior_reasoning}\n"
        "Audit the attempt for identity confusion and contradictions. Independently recall the person's death event. "
        "Return one canonical city only if specifically remembered; otherwise abstain. JSON only.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    requests = []
    for row in read_jsonl(args.responses):
        if row.get("Relation") != "personHasCityOfDeath":
            continue
        index = len(requests) + 1
        requests.append({
            "request_id": f"{index:05d}-000-death-reasoning-audit-{row['SubjectEntity']}",
            "row_index": index,
            "sample_index": 0,
            "SubjectEntity": row["SubjectEntity"],
            "Relation": "personHasCityOfDeath",
            "mode": "death_reasoning_audit",
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt(
                    str(row["SubjectEntity"]),
                    final_answer_segment(raw_content(row)),
                    reasoning_tail(str(row.get("reasoning") or "")),
                )},
            ],
        })
        if args.limit and len(requests) >= args.limit:
            break
    write_jsonl(args.output, requests)
    print(json.dumps({"output": str(args.output), "requests": len(requests)}, indent=2))


if __name__ == "__main__":
    main()
