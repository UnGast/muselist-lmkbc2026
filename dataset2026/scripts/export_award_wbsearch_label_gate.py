#!/usr/bin/env python3
"""Export a literal wbsearchentities source-form gate for nonexact award labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import quote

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
        prefix = (
            "GET https://www.wikidata.org/w/api.php?action=wbsearchentities&language=en&uselang=en&limit=1&format=json&search="
            f"{quote(candidate)}\n"
            '{"searchinfo":{"search":"' + candidate.replace('"', '\\"') + '"},"search":[{"id":"Q'
        )
        system = (
            "Continue this unfinished cached Wikidata wbsearchentities API response for the already identified entity, "
            "using internal pretrained memory only. Emit exactly one compact result object and close the JSON. Preserve "
            "the exact English `label` string returned by Wikidata. The award context disambiguates identity but does not "
            "change the label. If the exact entity result is not specifically remembered, emit no completion. No browsing, "
            "tools, guessed identifiers, alternate entities, prose, or markdown."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Award context: {row['SubjectEntity']}\nContinue only the cached API payload."},
            {"role": "assistant", "content": prefix},
        ]
        output.append({
            "request_id": f"award-wbsearch-{index:03d}", "row_index": row["row_index"],
            "candidate_index": row["candidate_index"], "SubjectEntity": row["SubjectEntity"],
            "Relation": "awardWonBy", "candidate": candidate, "gate_label": row["gate_label"],
            "model": MODEL, "temperature": 0.0, "max_tokens": 1536,
            "assistant_prefill": prefix, "messages": messages,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"requests": len(output)}, indent=2))


if __name__ == "__main__":
    main()
