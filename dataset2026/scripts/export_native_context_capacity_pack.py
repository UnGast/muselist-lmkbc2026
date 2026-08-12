#!/usr/bin/env python3
"""Export native-language/local-institution capacity memory prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
MODES = {
    "native_infobox": (
        "Silently infer the venue's country and the language/script most likely used by its official "
        "or local encyclopedia entry. Reconstruct the venue's canonical native name and the exact "
        "native-language infobox capacity field from internal memory. Resolve punctuation and digit "
        "grouping only after recalling that field."
    ),
    "federation_register": (
        "Act as the records officer for the relevant local or national sports federation. Silently "
        "identify the venue in the federation's own language and distinguish namesakes, former names, "
        "temporary configurations, and renovation-era figures. Recall the single official normal-event "
        "capacity that would appear in its venue licensing register."
    ),
    "local_press": (
        "Silently translate or transliterate the venue into its locally used name, then reconstruct a "
        "local sports-newspaper sentence introducing it (city, club or sport, and capacity). Use that "
        "native-language association to recall the exact published integer; do not estimate from venue type."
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
        for sample_index, (mode, instruction) in enumerate(MODES.items()):
            system = (
                "You are a multilingual venue-record specialist performing closed-book recall. "
                "Use only internal model memory: no tools, browsing, retrieval, external sources, or "
                "calculation from dimensions. Output JSON only with exact schema "
                '{"ObjectEntities":["integer"]}. Return an empty list unless you recall one exact '
                "published normal-event capacity. Never output a range, explanation, units, or an estimate."
            )
            user = (
                f"Venue label: {subject}\nRelation: hasCapacity\n"
                f"Memory route: {instruction}\n"
                "The answer must be the venue's exact normal-event spectator capacity as one integer. "
                "Do not use record attendance, temporary event expansion, area, construction cost, or a rounded guess."
            )
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"native-capacity-{row_index:03d}-{sample_index:02d}-{mode}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "hasCapacity",
                "mode": "native_context_capacity",
                "native_context": mode,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 4096,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    write_jsonl(args.output, requests)
    print(json.dumps({
        "purpose": "Train-only native-language and local-institution capacity recall gate.",
        "input": str(args.input),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "contexts": list(MODES),
        "subjects": len(rows),
        "requests": len(requests),
        "model": args.model,
    }, indent=2))


if __name__ == "__main__":
    main()
