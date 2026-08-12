#!/usr/bin/env python3
"""Export train-only cross-script/local-language death-city memory probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
ROUTES = {
    "native_infobox": (
        "Silently identify the person's likely native language and canonical native-script name. Then reconstruct "
        "the local-language encyclopedia infobox field meaning place of death, as though the native-script page "
        "rather than an English biography had activated your memory. Translate only the city value to its standard "
        "English name for output."
    ),
    "crossscript_aliases": (
        "Silently render the exact person's name in the original script plus two likely scholarly transliterations. "
        "Use each form as an independent memory cue for the death-place fact. Return a city only if at least two "
        "of those internal cues converge on the same city."
    ),
    "national_biography": (
        "Silently reconstruct a terse entry from the person's national biographical dictionary in its original "
        "language: native name, birth date/place, death date/place. Read only the death-place slot, distinguish it "
        "from burial place and residence, then translate the municipality to its standard English name."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "personHasCityOfDeath"]
    if args.limit:
        rows = rows[: args.limit]
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, (route, instruction) in enumerate(ROUTES.items()):
            system = (
                "You are a multilingual authority-record specialist testing a closed-book cross-script memory cue. "
                "Use only internal model knowledge: no tools, browsing, retrieval, or inference from nationality, "
                "career, residence, hospital, or burial place. Do the language and script work silently. Output "
                'valid JSON only with schema {"ObjectEntities":["city"]}. Return exactly one city/town/municipality, '
                "or an empty list if the exact person may be living or the death city is not recalled."
            )
            user = (
                f"Exact person: {subject}\nRelation: personHasCityOfDeath\nCross-script route: {instruction}\n"
                "Resolve namesakes before recalling the fact. Do not output countries, regions, explanations, "
                "multiple guesses, or a likely capital inferred from nationality."
            )
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"death-crossscript-{row_index:03d}-{sample_index:02d}-{route}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "personHasCityOfDeath",
                "mode": "crossscript_death_recall",
                "crossscript_route": route,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 4096,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    write_jsonl(args.output, requests)
    result = {
        "purpose": "Released-train-only cross-script/local-language death-city memory gate.",
        "input": str(args.input),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "routes": list(ROUTES),
        "subjects": len(rows),
        "requests": len(requests),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
