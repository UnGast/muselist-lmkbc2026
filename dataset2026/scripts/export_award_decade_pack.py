#!/usr/bin/env python3
"""Export disjoint decade-conditioned closed-book award prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
PARTITIONS = [
    ("pre_1950", "before 1950"),
    ("1950_1959", "from 1950 through 1959"),
    ("1960_1969", "from 1960 through 1969"),
    ("1970_1979", "from 1970 through 1979"),
    ("1980_1989", "from 1980 through 1989"),
    ("1990_1999", "from 1990 through 1999"),
    ("2000_2009", "from 2000 through 2009"),
    ("2010_2019", "from 2010 through 2019"),
    ("2020_present", "from 2020 through the present"),
]


def messages(subject: str, partition: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book award-recipient records using only internal model knowledge. "
                "Do not browse, retrieve, call tools, use external corpora, or query a knowledge base. "
                "Output valid JSON only as {\"Candidates\":[{\"recipient\":\"canonical name\",\"year\":2000}]}. "
                "Use an empty Candidates array when no exact pair is remembered."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Exact award: {subject}\nTime partition: {partition}\n"
                "Enumerate direct recipients whose award year lies only in this partition. "
                "The partition is only a memory-search cue. Include a recipient only when both exact-award membership "
                "and a four-digit year are remembered. Exclude nominees, presenters, jurors, related awards, predecessor "
                "or successor awards, countries, explanations, and duplicate aliases. Return up to 60 pairs. JSON only."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "official_release_20260808" / "train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row["Relation"] == "awardWonBy"]
    requests = []
    for row in rows:
        subject = str(row["SubjectEntity"])
        for index, (frame, partition) in enumerate(PARTITIONS):
            requests.append({
                "request_id": f"award-decade-{index:02d}-{subject}",
                "SubjectEntity": subject,
                "Relation": "awardWonBy",
                "mode": "award_decade_partition",
                "frame": frame,
                "model": args.model,
                "temperature": 0.2,
                "top_p": 1.0,
                "max_tokens": 8192,
                "reasoning_effort": "low",
                "messages": messages(subject, partition),
            })

    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Train-gated finer disjoint award enumeration.",
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(args.output),
        "model": args.model,
        "partitions": PARTITIONS,
        "request_count": len(requests),
        "predeclared_policies": ["decade_union", "decade_support2", "base_plus_decade_union", "base_plus_decade_support2"],
        "guardrail": "Subjects only; no target labels, retrieval, external facts, or overlapping intervals enter prompts.",
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
