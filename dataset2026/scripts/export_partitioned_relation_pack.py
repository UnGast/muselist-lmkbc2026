#!/usr/bin/env python3
"""Export disjoint closed-book probes for capacity bands or death-city regions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


CAPACITY_PARTITIONS = [
    ("under_2000", "strictly below 2,000"),
    ("2000_4999", "from 2,000 through 4,999"),
    ("5000_9999", "from 5,000 through 9,999"),
    ("10000_19999", "from 10,000 through 19,999"),
    ("20000_39999", "from 20,000 through 39,999"),
    ("40000_plus", "40,000 or greater"),
]

DEATH_PARTITIONS = [
    ("europe", "Europe, including Russia west of the Urals"),
    ("north_america", "North America, Central America, or the Caribbean"),
    ("south_america", "South America"),
    ("asia", "Asia, including Russia east of the Urals and the Middle East"),
    ("africa", "Africa"),
    ("oceania", "Oceania"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def messages(relation: str, subject: str, label: str, description: str) -> list[dict[str, str]]:
    if relation == "hasCapacity":
        system = (
            "You are a closed-book factual memory probe. Use only internal model knowledge; "
            "do not retrieve or infer from venue type. Return JSON only with exact schema "
            '{"ObjectEntities":["integer"]}. Return {"ObjectEntities":[]} unless the exact '
            "maximum published spectator/event capacity is remembered and lies in the stated band."
        )
        user = (
            f"Venue: {subject}\n"
            f"Capacity partition: {label} ({description}).\n"
            "First decide silently whether the exact venue capacity lies in this partition. "
            "If it does, return that exact integer. If it does not, or exact memory is absent, "
            "return an empty array. Do not return a rounded estimate, attendance record, old reduced "
            "capacity, population, year, dimensions, commas, units, or prose."
        )
    else:
        system = (
            "You are a closed-book biographical memory probe. Use only internal model knowledge. "
            "Return JSON only with exact schema {\"ObjectEntities\":[\"city\"]}. Return an empty "
            "array if the person is living, the death city is unknown, or it is outside the stated region."
        )
        user = (
            f"Person: {subject}\n"
            f"Death-city partition: {label} ({description}).\n"
            "First decide silently whether the person is deceased and whether the actual city of death "
            "is in this partition. If so, return only that city. Otherwise return an empty array. "
            "Do not return birthplace, residence, burial place, country, hospital, explanation, or guess."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=["hasCapacity", "personHasCityOfDeath"], required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row["Relation"] == args.relation]
    rows = rows[args.offset : args.offset + args.limit if args.limit else None]
    partitions = CAPACITY_PARTITIONS if args.relation == "hasCapacity" else DEATH_PARTITIONS
    requests = []
    for row_index, row in enumerate(rows, start=args.offset):
        for partition_index, (label, description) in enumerate(partitions):
            requests.append(
                {
                    "request_id": f"partition-{args.relation}-{row_index:03d}-{partition_index}-{label}",
                    "row_index": row_index,
                    "sample_index": partition_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": args.relation,
                    "mode": "disjoint_partition_probe",
                    "partition": label,
                    "partition_description": description,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": messages(args.relation, str(row["SubjectEntity"]), label, description),
                }
            )
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Disjoint train-gated latent-memory partition probe; no target labels in prompts.",
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "relation": args.relation,
        "offset": args.offset,
        "target_rows": len(rows),
        "partitions": [{"label": a, "description": b} for a, b in partitions],
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
