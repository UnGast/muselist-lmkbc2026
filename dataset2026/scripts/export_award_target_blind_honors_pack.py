#!/usr/bin/env python3
"""Export a target-award-blind honors reconstruction gate."""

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
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()

    pairs = {}
    for row in read_jsonl(args.gate_pack):
        key = (str(row["SubjectEntity"]), str(row["candidate"]))
        if normalize_string(key[0]) == normalize_string(key[1]):
            continue
        pairs.setdefault(key, row)

    requests = []
    for pair_index, ((target_award, candidate), source) in enumerate(pairs.items(), 1):
        for sample_index, (surface, cue) in enumerate(SURFACES.items()):
            system = (
                "Use internal pretrained memory only. Reconstruct the exact formal titles of awards or honors that "
                "the named person or entity directly received. Do not infer awards from occupation, nationality, "
                "nominations, memberships, or associated organizations. Return valid JSON only as "
                '{"Awards":["exact formal award title"]}, with at most twelve distinct titles, or an empty list. '
                "No recipient names, years, prose, browsing, tools, guesses, abbreviations, or approximate titles."
            )
            user = f"Exact candidate: {candidate}\nMemory surface: {cue}\nList specifically remembered received awards."
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            requests.append({
                "request_id": f"award-target-blind-{pair_index:03d}-{surface}",
                "row_index": source["row_index"],
                "candidate_index": source["candidate_index"],
                "sample_index": sample_index,
                "SubjectEntity": target_award,
                "Relation": "awardWonBy",
                "candidate": candidate,
                "gate_label": bool(source["gate_label"]),
                "variant": surface,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(messages, sort_keys=True).encode()
                ).hexdigest(),
                "messages": messages,
            })

    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Target-award-blind candidate honors reconstruction gate",
        "source_gate": str(args.gate_pack),
        "pairs": len(pairs),
        "requests": len(requests),
        "surfaces": list(SURFACES),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "selection_rule_declared_before_inference": (
            "accept iff normalized exact target award title occurs in at least 2 of 3 reconstructed honors lists"
        ),
        "gate_declared_before_inference": (
            "precision >= 0.85, recall >= 0.35, true positives on at least 5 awards"
        ),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
