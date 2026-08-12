#!/usr/bin/env python3
"""Export regional-directory reconstruction prompts for venue capacity recall."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODES = {
    "regional_almanac": (
        "Silently reconstruct the sports-almanac table for the target's city/region: nearby venues, sports, aliases, "
        "and listed capacities. Find the exact target row in that reconstructed table and copy its capacity."
    ),
    "namesake_graph": (
        "Silently build an identity graph containing the target, similarly named venues, nearby schools/clubs, old "
        "and new stadium names, and their capacities. Resolve the exact target node before copying its capacity."
    ),
    "historical_register": (
        "Silently reconstruct a chronological venue register: opening, renamings, renovations, temporary seating, "
        "and published capacity figures. Return the highest published spectator capacity belonging to the exact venue."
    ),
}


def messages(subject: str, mode: str) -> list[dict[str, str]]:
    system = (
        "You reconstruct closed-book reference context from internal model memory. Do not browse, retrieve, use tools, "
        "or introduce external facts. Do not estimate from venue type. " + MODES[mode] + " "
        'Return valid JSON only as {"ObjectEntities":["integer"]}. Return one integer without commas/units, or an '
        "empty list if reconstruction does not yield an entity-specific value."
    )
    user = (
        f"SubjectEntity: {subject}\nRelation: hasCapacity\n"
        "Definition: maximum published spectator/event capacity of this exact venue. Location text is only for identity.\n"
        "Reconstruct the surrounding reference context silently, then return only the target capacity JSON."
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
        for sample_index, mode in enumerate(MODES):
            requests.append({
                "request_id": f"directory-{row_index:03d}-{mode}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": "hasCapacity",
                "mode": "regional_directory_capacity",
                "directory_mode": mode,
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": messages(str(row["SubjectEntity"]), mode),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Train-only regional reference-context reconstruction for exact venue capacity recall.",
        "input": str(args.input),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "modes": list(MODES),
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
