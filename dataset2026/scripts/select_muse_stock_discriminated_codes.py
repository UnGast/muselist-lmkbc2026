#!/usr/bin/env python3
"""Select ticker claims chosen in at least two of three discrimination views."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def choice(text: str) -> str:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return ""
    value = payload.get("Choice", "") if isinstance(payload, dict) else ""
    return str(value).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--decode-pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    decoded_by_pair = defaultdict(list)
    for row in read_jsonl(args.decode_pack):
        decoded_by_pair[(row["SubjectEntity"], row["listing_code"])].append(row)

    votes = defaultdict(Counter)
    audit = []
    for row in read_jsonl(args.responses):
        selected = choice(raw_content(row))
        votes[(row["SubjectEntity"], row["claimed_code"])][selected] += 1
        audit.append({
            "SubjectEntity": row["SubjectEntity"],
            "claimed_code": row["claimed_code"],
            "choices": row["choices"],
            "selected": selected,
        })

    selected_rows = []
    pair_audit = []
    for pair, counts in votes.items():
        subject, claimed = pair
        support = counts[claimed]
        accepted = support >= 2
        pair_audit.append({
            "SubjectEntity": subject,
            "claimed_code": claimed,
            "votes": dict(counts),
            "claimed_support": support,
            "accepted": accepted,
        })
        if accepted:
            selected_rows.extend(decoded_by_pair[pair])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, selected_rows)
    write_jsonl(args.output.with_name("discrimination_response_audit.jsonl"), audit)
    write_jsonl(args.output.with_name("discrimination_pair_audit.jsonl"), pair_audit)
    print(json.dumps({
        "pairs": len(votes),
        "accepted_pairs": sum(row["accepted"] for row in pair_audit),
        "decode_requests": len(selected_rows),
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
