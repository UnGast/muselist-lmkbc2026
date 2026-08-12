#!/usr/bin/env python3
"""Refine a same-model coarse death city to the exact municipality."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"


def digest(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city-responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = []
    for index, row in enumerate(read_jsonl(args.city_responses), 1):
        coarse = raw_content(row).strip().strip(". ").strip()
        if not coarse or coarse.upper() == "UNKNOWN":
            continue
        subject = str(row["SubjectEntity"])
        date = str(row.get("recalled_death_date") or "")
        system = (
            "You are resolving the exact municipality in a closed-book biographical death authority record. "
            "A prior same-model completion supplied a possibly coarse metro city. Reconstruct the underlying biography "
            "from internal memory and decide whether the actual death municipality was a borough, suburb, nearby town, "
            "or different municipality. Return JSON only: {\"municipality\":string|null}. Use the canonical English "
            "municipality label. Return null if the supplied city is already the most specific remembered municipality "
            "or if no more specific correction is specifically remembered. Do not guess from hospitals, residences, "
            "burial places, geography, or nationality. No browsing or tools."
        )
        user = (
            f"Exact person: {subject}\nTentative death date: {date}\n"
            f"Prior coarse death city: {coarse}\nReturn only a specifically remembered municipality correction."
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        output.append({
            "request_id": f"death-municipality-refine-{index:03d}",
            "row_index": row.get("row_index", index),
            "sample_index": 0,
            "SubjectEntity": subject,
            "Relation": "personHasCityOfDeath",
            "variant": "date_city_municipality_refinement",
            "recalled_death_date": date,
            "coarse_city": coarse,
            "model": MODEL,
            "temperature": 0.0,
            "max_tokens": 1024,
            "prompt_sha256": digest(messages),
            "messages": messages,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"requests": len(output), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
