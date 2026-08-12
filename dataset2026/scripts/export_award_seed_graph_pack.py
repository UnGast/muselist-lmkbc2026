#!/usr/bin/env python3
"""Expand high-confidence award seeds through temporal/co-recipient graph edges."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
ROUTES = {
    "temporal_neighbors": (
        "For each anchor, silently locate the edition/year in the exact award's chronology, then recall recipients "
        "from the immediately preceding and following editions. This is local graph traversal, not a fresh full list."
    ),
    "corecipient_links": (
        "For each anchor, silently reconstruct the exact edition and recover other recipients jointly awarded in "
        "that same edition. Follow only explicit co-recipient links for this exact award."
    ),
    "citation_biography_links": (
        "For each anchor, silently complete memorized award citations and biographies of the form 'X and Y received "
        "the exact award' or 'the award went to X, Y, and Z'. Recover only missing recipient-name slots."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seeds", type=int, default=16)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    seed_map = {(str(r["SubjectEntity"]), str(r["Relation"])): [str(x) for x in r.get("ObjectEntities", [])]
                for r in read_jsonl(args.seeds)}
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "awardWonBy"]
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        seeds = seed_map.get((subject, "awardWonBy"), [])[:args.max_seeds]
        for sample_index, (route, instruction) in enumerate(ROUTES.items()):
            system = (
                "You are an exacting awards archivist performing closed-book associative graph traversal. Use only "
                "internal model knowledge; no tools, browsing, retrieval, or external facts. The supplied anchors are "
                "candidate recipients and may contain mistakes: ignore any anchor you cannot confidently place in the "
                "exact award. Never output the anchors themselves. " + instruction + " Return valid JSON only as "
                "{\"ObjectEntities\":[\"name\",\"...\"]}. Return canonical recipient entities only, up to 80. "
                "Exclude nominees, presenters, jurors, related awards, years, explanations, and speculative names."
            )
            user = f"Exact award: {subject}\nAnchor candidate recipients: {json.dumps(seeds, ensure_ascii=False)}"
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"award-seed-graph-{row_index:03d}-{sample_index:02d}-{route}",
                "row_index": row_index, "sample_index": sample_index,
                "SubjectEntity": subject, "Relation": "awardWonBy", "route": route,
                "model": args.model, "temperature": 0.0, "max_tokens": 4096,
                "seed_count": len(seeds), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {"purpose": "Train-gated award seed-graph expansion", "input": str(args.input),
                "seeds": str(args.seeds), "output": str(args.output),
                "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "routes": list(ROUTES), "subjects": len(rows), "requests": len(requests), "model": args.model}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
