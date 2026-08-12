#!/usr/bin/env python3
"""Export Muse-only coarse capacity classification probes.

The model is deliberately not shown any exact candidate values.  This makes the
coarse range prediction an independent memory signal that can later select among
already-saved Muse capacity candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
BRACKETS = "under1000, 1000-4999, 5000-9999, 10000-19999, 20000-39999, 40000plus, unknown"
VIEWS = {
    "venue_registrar": (
        "Act as a meticulous international stadium registrar. Resolve the exact venue, its city/country, "
        "venue type, and scale from internal knowledge, then classify its normal official spectator capacity."
    ),
    "event_planner": (
        "Act as a senior event operations planner who recognizes venues from seating plans and event listings. "
        "Estimate only the broad attendance tier that this exact venue normally supports."
    ),
    "local_historian": (
        "Act as a local sports-history archivist. Disambiguate namesakes and renovations internally, and recall "
        "the broad capacity band most strongly associated with the named venue."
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
        for sample_index, (view, identity) in enumerate(VIEWS.items()):
            system = (
                f"{identity} Use closed-book internal model knowledge only: no browsing, retrieval, tools, or "
                "external facts. This is a coarse classification task, not an exact-number question. Return valid "
                f"JSON only as {{\"capacity_bracket\":\"LABEL\"}}, where LABEL is exactly one of: {BRACKETS}. "
                "Use unknown only when you cannot identify the venue at all. Do not include explanations or numbers."
            )
            user = f"Venue: {subject}\nRelation: hasCapacity\nClassify its normal official spectator capacity."
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"capacity-bracket-{row_index:03d}-{sample_index:02d}-{view}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "hasCapacity",
                "mode": "capacity_bracket",
                "view": view,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 128,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Released-train-only independent coarse capacity classification for Muse candidate selection.",
        "input": str(args.input),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "views": list(VIEWS),
        "subjects": len(rows),
        "requests": len(requests),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
