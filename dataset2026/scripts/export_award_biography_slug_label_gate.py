#!/usr/bin/env python3
"""Resolve exact enwiki biography titles for verified noncanonical award labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("canonical_responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    truth = {
        row["SubjectEntity"]: {normalize_string(value) for value in canonical_objects(row)}
        for row in read_jsonl(args.gold) if row.get("Relation") == "awardWonBy"
    }
    output = []
    for index, row in enumerate(read_jsonl(args.canonical_responses), 1):
        candidate = str(row["candidate"])
        if normalize_string(candidate) in truth[row["SubjectEntity"]]:
            continue
        system = (
            "Resolve the exact current English Wikipedia article for this already-identified person or entity. The "
            "award and edition are identity disambiguators only. Return JSON only with the exact title after `/wiki/`, "
            'using underscores: {"article_slug":string|null}. Preserve canonical accents, initials, middle names, and '
            "parenthetical disambiguation. Use null unless the exact existing slug is specifically remembered. Do not "
            "judge award membership, substitute another entity, browse, use tools, invent a plausible title, or add prose."
        )
        user = (f"Entity surface: {candidate}\nAward context: {row['SubjectEntity']}\n"
                f"Edition: {row['edition']}\nSource record key: {row['source_key']}")
        output.append({"request_id": f"award-biography-slug-{index:03d}", "row_index": row["row_index"],
                       "candidate_index": row["candidate_index"], "SubjectEntity": row["SubjectEntity"],
                       "Relation": "awardWonBy", "candidate": candidate, "gate_label": row["gate_label"],
                       "model": MODEL, "temperature": 0.0, "max_tokens": 1024,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"requests": len(output)}, indent=2))


if __name__ == "__main__":
    main()
