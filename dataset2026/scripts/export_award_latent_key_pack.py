#!/usr/bin/env python3
"""Export closed-book award-recipient probes using latent token-surface keys."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
ROUTES = {
    "official_abbreviation": (
        "Silently resolve the awarding body, original-language title, and official abbreviation or compact title. "
        "Use that short token sequence as the memory key, as if completing names strongly indexed under it."
    ),
    "credential_phrase": (
        "Silently complete many biographical credential fragments of the exact form '[PERSON], recipient/winner of "
        "[EXACT AWARD]'. Recover the person slots that are strongly memorized with this exact phrase; do not infer "
        "people merely from field or prestige."
    ),
    "issuer_directory_header": (
        "Use visual token memory: imagine the awarding body's official recipient-directory page header, navigation "
        "label, and compact rows immediately below it. Read recipient entity names from that internal directory view."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "awardWonBy"]
    if args.limit:
        rows = rows[: args.limit]
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, (route, instruction) in enumerate(ROUTES.items()):
            system = (
                "You recover recipients of one exact award through a closed-book latent token-surface key. Use only "
                "internal model knowledge; no tools, browsing, retrieval, or external facts. Resolve the exact award "
                "and awarding body before recalling recipients. Return valid JSON only as "
                '{"ObjectEntities":["recipient", "..."]}. Return up to 120 canonical recipient entities you specifically '
                "associate with this exact award. Do not output years, nominees, jurors, presenters, related awards, "
                "explanations, or generally famous people. Abstain rather than pad."
            )
            user = (
                f"Exact award: {subject}\nRelation: awardWonBy\nLatent memory key: {instruction}\n"
                "Recipients may be people, organizations, teams, or works; output the awarded entity itself."
            )
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"award-latent-key-{row_index:03d}-{sample_index:02d}-{route}",
                "row_index": row_index, "sample_index": sample_index,
                "SubjectEntity": subject, "Relation": "awardWonBy",
                "mode": "award_latent_key", "latent_key_route": route,
                "model": args.model, "temperature": 0.0, "max_tokens": 8192,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    write_jsonl(args.output, requests)
    result = {
        "purpose": "Released-train-only latent token-surface key award recall gate.",
        "input": str(args.input), "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "routes": list(ROUTES), "subjects": len(rows), "requests": len(requests), "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
