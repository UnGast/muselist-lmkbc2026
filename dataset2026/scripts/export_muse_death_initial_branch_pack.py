#!/usr/bin/env python3
"""Probe disjoint initial-letter memory branches for death cities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"
BRANCHES = ("A-E", "F-J", "K-O", "P-T", "U-Z")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "personHasCityOfDeath"][: args.limit or None]
    output = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, branch in enumerate(BRANCHES):
            system = (
                "You are performing a disjoint lexical-memory scan for an exact biographical fact using internal memory only. "
                f"This scan may emit a city only if its canonical English city name begins in letter range {branch}. "
                "Silently test death infobox memory, obituary wording, and biographical prose, but do not output evidence. "
                'Return JSON only: {"city":string|null}. Use null unless one city in this branch is specifically remembered as '
                "the person's city of death. Never substitute birthplace, residence, burial place, region, or country. "
                "No browsing, tools, guesses, alternatives, or explanations."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Exact person: {subject}"}]
            output.append({
                "request_id": f"death-initial-{row_index:03d}-{sample_index:02d}-{branch}", "row_index": row_index,
                "sample_index": sample_index, "SubjectEntity": subject, "Relation": "personHasCityOfDeath",
                "variant": branch, "model": MODEL, "temperature": 0.0, "max_tokens": 512,
                "prompt_sha256": hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                "messages": messages,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"subjects": len(rows), "requests": len(output)}, indent=2))


if __name__ == "__main__":
    main()
