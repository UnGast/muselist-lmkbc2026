#!/usr/bin/env python3
"""Export geographically partitioned closed-book award-roster prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


PARTITIONS = {
    "europe": "Europe, including Russia and transcontinental European identities",
    "americas": "North America, Central America, South America, and the Caribbean",
    "asia_oceania": "Asia, the Middle East, Australia, New Zealand, and Pacific islands",
    "africa_stateless": "Africa, stateless or multinational entities, and recipients not safely assignable elsewhere",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "awardWonBy"]
    if args.limit:
        rows = rows[: args.limit]
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, (partition, scope) in enumerate(PARTITIONS.items()):
            system = (
                "You are a closed-book international award-roster archivist. Recover direct recipients of the exact "
                "named award from internal pretrained memory only: no browsing, retrieval, tools, or external facts. "
                "This call is one geographic shard of a larger ledger. Include a recipient only when their country of "
                "citizenship, origin, institutional representation, or team identity belongs in the stated shard. "
                "Do not include nominees, presenters, jurors, related-award recipients, or plausible famous people. "
                "Do not duplicate uncertain cross-region recipients: if regional assignment is unclear, reserve them "
                "for the stateless/multinational shard. Return strict JSON only as "
                '{"ObjectEntities":["recipient"]}. An empty list is valid.'
            )
            user = (
                f"Exact award or honor: {subject}\n"
                f"Geographic shard: {scope}\n"
                "Reconstruct every specifically remembered direct recipient in this shard across the award's history."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            requests.append({
                "request_id": f"award-geo-{row_index:03d}-{sample_index}-{partition}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "awardWonBy",
                "variant": partition,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 8192,
                "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                "messages": messages,
            })
    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "released-train-only geographic memory partition of exact award rosters",
        "subjects": len(rows),
        "partitions": PARTITIONS,
        "requests": len(requests),
        "prospective_policies": [
            "each fixed shard standalone diagnostic",
            "four-shard union standalone replacement",
            "four-shard union with active-style award predictions",
            "fallback on active-style empty",
        ],
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
