#!/usr/bin/env python3
"""Export isolated reverse-evidence checks for saved death-city candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


VIEWS = {
    "city_index": (
        "Start from the candidate municipality, not from the person. Silently reconstruct the municipality's "
        "notable-deaths/local-biography index and decide whether this exact person is remembered there."
    ),
    "obituary_clause": (
        "Silently reconstruct the short obituary or biographical lead for this exact person, especially the literal "
        "died-at/died-in clause, and test whether it names or resolves to the candidate municipality."
    ),
    "institution_geocode": (
        "Silently recall the person's death setting or named hospital/home/institution and geocode that setting to its "
        "municipality; test whether the resulting municipality is the candidate."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    requests = []
    pair_index = 0
    for row_index, row in enumerate(read_jsonl(args.audit), start=1):
        subject = str(row["SubjectEntity"])
        for candidate in row.get("candidates", []):
            pair_index += 1
            for sample_index, (view, instruction) in enumerate(VIEWS.items()):
                system = (
                    "You are checking one closed-book biographical place claim using a deliberately isolated reverse "
                    "evidence path. Use internal memory only: no browsing, tools, retrieval, or outside facts. "
                    + instruction
                    + " Distinguish city of death from birthplace, residence, workplace, burial place, obituary dateline, "
                    "country, and region. Return JSON only as {\"verdict\":\"supported\"}, "
                    "{\"verdict\":\"rejected\"}, or {\"verdict\":\"unknown\"}. Use supported only for a positive "
                    "memory match; use unknown rather than guessing."
                )
                user = (
                    f"Person: {subject}\nCandidate municipality: {candidate}\n"
                    "Check only this exact person-municipality pair through the assigned evidence path."
                )
                requests.append({
                    "request_id": f"death-reverse-{pair_index:03d}-{view}",
                    "row_index": row_index,
                    "pair_index": pair_index,
                    "sample_index": sample_index,
                    "SubjectEntity": subject,
                    "Relation": "personHasCityOfDeath",
                    "candidate": str(candidate),
                    "view": view,
                    "model": args.model,
                    "temperature": 0.0,
                    "max_tokens": args.max_tokens,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                })

    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, requests)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    manifest = {
        "purpose": "Released-train isolated reverse-evidence checks over the saved death-city pool.",
        "audit": str(args.audit),
        "output": str(args.output),
        "output_sha256": digest,
        "candidate_pairs": pair_index,
        "views": list(VIEWS),
        "requests": len(requests),
        "model": args.model,
        "max_tokens": args.max_tokens,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
