#!/usr/bin/env python3
"""Export alternate-representation probes for closed-book venue capacity recall."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
ROUTES = {
    "number_words": (
        "Do not begin from decimal digits. First retrieve the capacity as spoken cardinal-number "
        "words in the venue's local language and in English. Reconcile the two verbal memories, then "
        "convert the agreed wording to decimal digits."
    ),
    "digit_ledger": (
        "Retrieve the capacity as a fixed-width digit ledger: silently decide the number of digits, "
        "then recall each place from most significant to least significant, and verify the digit sum. "
        "Only after that ledger is stable should you concatenate it into the final integer."
    ),
    "scoreboard_image": (
        "Use visual memory rather than verbal guessing. Silently imagine the venue's official profile "
        "or stadium scoreboard showing CAPACITY, render the remembered number as separated seven-segment "
        "digits, read it back twice, and return the integer only if both readings agree."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "hasCapacity"]
    if args.limit:
        rows = rows[: args.limit]
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, (route, instruction) in enumerate(ROUTES.items()):
            system = (
                "You are probing closed-book memory for an exact venue fact through an alternate mental "
                "representation. Use internal model memory only; no tools, browsing, retrieval, estimation, "
                "or calculation from venue dimensions. Do all representation work silently. Return valid JSON "
                'only with exact schema {"ObjectEntities":["integer"]}. Return an empty list if the alternate '
                "representation does not yield one exact remembered normal-event spectator capacity."
            )
            user = (
                f"Venue: {subject}\nRelation: hasCapacity\n"
                f"Alternate memory route: {instruction}\n"
                "Reject record attendance, temporary layouts, renovation dates, rounded size-class guesses, "
                "and capacities belonging to a namesake. Output exactly one unformatted decimal integer or empty."
            )
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"capacity-representation-{row_index:03d}-{sample_index:02d}-{route}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "hasCapacity",
                "mode": "capacity_representation_recall",
                "representation_route": route,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 4096,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    write_jsonl(args.output, requests)
    result = {
        "purpose": "Train-only alternate-tokenization/mental-representation capacity recall gate.",
        "input": str(args.input),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "routes": list(ROUTES),
        "subjects": len(rows),
        "requests": len(requests),
        "model": args.model,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
