#!/usr/bin/env python3
"""Export same-model reverse-association selectors for capacity candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, parse_float, read_jsonl, write_jsonl


MODES = {
    "reverse_index": (
        "Treat every candidate number as a reverse index into venue memory. For each number, silently recall which "
        "specific stadium or facility names are associated with it. Select a number only when the recalled venue "
        "identity matches the subject; do not start by estimating the subject's size."
    ),
    "wrong_owner_elimination": (
        "For each candidate, silently test whether it evokes a different known venue, a construction year, an "
        "attendance figure, or a generic round-number guess. Eliminate wrong-owner and non-capacity values, then "
        "select the surviving candidate tied to this exact subject."
    ),
    "history_alignment": (
        "Silently reconstruct this exact venue's naming, location, sport, renovations, and published capacity history. "
        "Then align that remembered history against the candidate numbers and select the highest published maximum "
        "that genuinely belongs to the venue."
    ),
}


def numeric_candidates(row: dict, top_k: int) -> list[str]:
    result = []
    seen = set()
    for value in canonical_objects(row):
        parsed = parse_float(value)
        if parsed is None or parsed <= 0:
            continue
        normalized = str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else str(parsed)
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
        if len(result) == top_k:
            break
    return result


def messages(subject: str, candidates: list[str], mode: str) -> list[dict[str, str]]:
    system = (
        "You are performing closed-book reverse associative recall, not ordinary multiple choice. Use only internal "
        "model memory; no tools, browsing, retrieval, databases, or outside facts. " + MODES[mode] + " "
        'Return JSON only as {"ObjectEntities":["candidate"]}. Return exactly one listed candidate or an empty list. '
        "Never output an unlisted number."
    )
    user = (
        f"SubjectEntity: {subject}\nRelation: hasCapacity\n"
        "Definition: maximum published spectator/event capacity of this exact venue.\n"
        f"Candidate reverse-index keys: {json.dumps(candidates)}\n"
        "Perform the reverse association silently and return only the JSON answer."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "hasCapacity"]
    if args.limit:
        rows = rows[: args.limit]
    requests = []
    for row_index, row in enumerate(rows, start=1):
        candidates = numeric_candidates(row, args.top_k)
        for sample_index, mode in enumerate(MODES):
            requests.append({
                "request_id": f"reverse-{row_index:03d}-{mode}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": "hasCapacity",
                "mode": "reverse_capacity_association",
                "association_mode": mode,
                "candidate_values": candidates,
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": messages(str(row["SubjectEntity"]), candidates, mode),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    manifest = {
        "purpose": "Train-only reverse-association capacity selector over existing same-model candidates.",
        "input": str(args.input),
        "output": str(args.output),
        "output_sha256": digest,
        "top_k": args.top_k,
        "subject_count": len(rows),
        "modes": list(MODES),
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
