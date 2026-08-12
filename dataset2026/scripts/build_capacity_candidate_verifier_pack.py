#!/usr/bin/env python3
"""Build a candidate-specific capacity keep/drop verifier prompt pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, parse_float, read_jsonl


SYSTEM = (
    "You are a closed-book verifier for venue capacity facts. Use only internal knowledge; no web, no lookup. "
    'Return valid JSON only with schema {"ObjectEntities":["keep"]} or {"ObjectEntities":["drop"]}. '
    "Return keep only if the candidate number is a remembered official, listed, or standard spectator/event capacity "
    "for the exact venue. Return drop if the number looks generic, estimated, a city population, an attendance record, "
    "a year, a cost, a floor area, a temporary layout, or if you are not confident."
)

TEMPLATES = [
    (
        "SubjectEntity: {subject}\n"
        "Relation: hasCapacity\n"
        "Candidate capacity: {candidate}\n"
        "Should this exact capacity be kept for the exact named venue?"
    ),
    (
        "Closed-book check for venue capacity.\n"
        "Venue: {subject}\n"
        "Proposed ObjectEntity: {candidate}\n"
        "Return keep only if this is the official/common listed capacity."
    ),
    (
        "Is {candidate} a real remembered capacity for {subject}, precise enough for a 5% tolerance? "
        "Return drop for generic round guesses or uncertain values."
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="Limit capacity rows after filtering; zero means all.")
    args = parser.parse_args()

    rows = read_jsonl(args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_rows = []
    requests = []
    capacity_seen = 0
    for row_index, row in enumerate(rows):
        if row.get("Relation") != "hasCapacity":
            continue
        if args.limit and capacity_seen >= args.limit:
            break
        capacity_seen += 1
        for candidate_index, obj in enumerate(canonical_objects(row)):
            value = parse_float(obj)
            if value is None:
                continue
            source = {
                "row_index": row_index,
                "candidate_index": candidate_index,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "CandidateCapacity": obj,
            }
            source_rows.append(source)
            for sample_index in range(args.samples):
                template = TEMPLATES[sample_index % len(TEMPLATES)]
                requests.append(
                    {
                        "request_id": f"capacity_verify:{row_index}:{candidate_index}:s{sample_index}",
                        "row_index": row_index,
                        "candidate_index": candidate_index,
                        "sample_index": sample_index,
                        "SubjectEntity": row["SubjectEntity"],
                        "Relation": row["Relation"],
                        "CandidateCapacity": obj,
                        "mode": "capacity_candidate_verifier",
                        "model": args.model,
                        "temperature": args.temperature,
                        "max_tokens": args.max_tokens,
                        "messages": [
                            {"role": "system", "content": SYSTEM},
                            {
                                "role": "user",
                                "content": template.format(subject=row["SubjectEntity"], candidate=obj),
                            },
                        ],
                    }
                )

    with args.output.open("w", encoding="utf-8") as handle:
        for request in requests:
            handle.write(json.dumps(request, ensure_ascii=False, sort_keys=True) + "\n")
    source_path = args.output.with_suffix(".source_rows.jsonl")
    with source_path.open("w", encoding="utf-8") as handle:
        for row in source_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "baseline": str(args.baseline),
        "output": str(args.output),
        "source_rows": str(source_path),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "samples": args.samples,
        "candidate_count": len(source_rows),
        "request_count": len(requests),
        "capacity_rows": capacity_seen,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} requests for {len(source_rows)} capacity candidates to {args.output}")


if __name__ == "__main__":
    main()
