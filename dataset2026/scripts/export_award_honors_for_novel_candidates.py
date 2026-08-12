#!/usr/bin/env python3
"""Export five target-title-blind honors views for identity-cleared candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import normalize_string, read_jsonl, write_jsonl


SURFACES = {
    "biography_infobox": "the awards/honours field of the candidate's canonical biography infobox",
    "official_profile": "the honors section of the candidate's official institutional profile",
    "curriculum_vitae": "the awards and distinctions section of the candidate's curriculum vitae or official résumé",
    "encyclopedia_lead": "the honors explicitly named in the lead and career summary of the canonical encyclopedia biography",
    "award_citation_index": "an alphabetical index of the candidate's formal award citations and prize announcements",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--novelty-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()
    pairs = [row for row in read_jsonl(args.novelty_audit) if row.get("predicted_novel") is True]
    requests = []
    for pair_index, row in enumerate(pairs, 1):
        target = str(row["SubjectEntity"])
        candidate = str(row["candidate"])
        if normalize_string(target) == normalize_string(candidate):
            continue
        for sample_index, (surface, cue) in enumerate(SURFACES.items()):
            system = (
                "Use internal pretrained memory only. Reconstruct the exact formal titles of awards or honors that "
                "the named person or entity directly received. Do not infer awards from occupation, nationality, "
                "nominations, memberships, or associated organizations. Return valid JSON only as "
                '{"Awards":["exact formal award title"]}, with at most twelve distinct titles, or an empty list. '
                "No recipient names, years, prose, browsing, tools, guesses, abbreviations, or approximate titles."
            )
            user = f"Exact candidate: {candidate}\nMemory surface: {cue}\nList specifically remembered received awards."
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            requests.append({
                "request_id": f"award-novel-honors-{pair_index:03d}-{surface}",
                "SubjectEntity": target,
                "Relation": "awardWonBy",
                "candidate": candidate,
                "source_support": row["source_support"],
                "oracle_kind": row["oracle_kind"],
                "sample_index": sample_index,
                "variant": surface,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                "messages": messages,
            })
    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Five target-title-blind honors views for identity-cleared, support>=5 candidates",
        "novelty_audit_sha256": hashlib.sha256(args.novelty_audit.read_bytes()).hexdigest(),
        "pairs": len(requests) // len(SURFACES),
        "requests": len(requests),
        "surfaces": list(SURFACES),
        "selection_rule": "accept iff exact target title occurs in at least 2 of 5 views",
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
