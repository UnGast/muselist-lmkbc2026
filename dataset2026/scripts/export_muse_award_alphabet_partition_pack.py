#!/usr/bin/env python3
"""Export alphabet-partitioned closed-book award roster prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
PARTITIONS = {
    "a_f": "A through F",
    "g_l": "G through L",
    "m_r": "M through R",
    "s_z": "S through Z",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "awardWonBy"]
    if args.limit:
        rows = rows[:args.limit]
    requests = []
    for i, row in enumerate(rows, 1):
        award = str(row["SubjectEntity"])
        for j, (variant, letters) in enumerate(PARTITIONS.items()):
            system = (
                "You are an award-archive alphabetization specialist working from internal memory only. Reconstruct "
                "recipients of the exact award, but output only recipient entities whose family name (for a person) "
                f"or canonical entity name begins with letters {letters}. Cover the full award history, not merely "
                "recent or famous recipients. Do not output anyone outside the assigned range. No browsing, tools, "
                "citations, years, explanations, or invented placeholders. Output one canonical recipient name per line."
            )
            user = f"Award: {award}\nAlphabet range: {letters}\nBegin the exhaustive partition roster."
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"award-alpha-{i:03d}-{j:02d}-{variant}", "row_index": i,
                "sample_index": j, "SubjectEntity": award, "Relation": "awardWonBy", "variant": variant,
                "model": MODEL, "temperature": 0.0, "max_tokens": 4096,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {"input": str(args.input), "output": str(args.output), "awards": len(rows),
                "requests": len(requests), "model": MODEL, "partitions": PARTITIONS}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
