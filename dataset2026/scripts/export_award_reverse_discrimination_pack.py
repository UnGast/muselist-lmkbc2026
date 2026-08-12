#!/usr/bin/env python3
"""Turn a balanced award-candidate gate into reverse award-title discrimination."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


VIEWS = (
    "the recipient's official honors biography",
    "the awarding body's recipient index",
    "a chronological award-edition table",
)


def rank(seed: str, value: str) -> str:
    return hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()

    source = list(read_jsonl(args.gate_pack))
    awards = sorted({str(row["SubjectEntity"]) for row in source})
    requests = []
    for pair_index, row in enumerate(source, 1):
        target = str(row["SubjectEntity"])
        candidate = str(row["candidate"])
        decoys = sorted(
            (award for award in awards if award != target),
            key=lambda award: rank(candidate, award),
        )[:2]
        core = [target, *decoys]
        for sample_index, view in enumerate(VIEWS):
            shift = sample_index % len(core)
            choices = core[shift:] + core[:shift] + ["NONE"]
            system = (
                "Use internal pretrained memory only. Identify which one of the listed awards or honors the exact "
                "person or entity directly received. The names are matched plausible alternatives; do not assume the "
                "first or most famous one is correct. Choose NONE unless a direct recipient record is specifically "
                "remembered. Return valid JSON only as {\"Choice\":\"exact award title or NONE\"}. No prose, web, "
                "tools, inference from occupation alone, honorary association, nominations, or approximate titles."
            )
            user = (
                f"Exact candidate: {candidate}\nIndependent memory view: {view}\n"
                f"Award choices: {json.dumps(choices, ensure_ascii=False)}\n"
                "Which exact award directly lists this candidate as a recipient?"
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            requests.append({
                "request_id": f"award-reverse-discriminate-{pair_index:03d}-{sample_index}",
                "row_index": row["row_index"],
                "candidate_index": row["candidate_index"],
                "sample_index": sample_index,
                "SubjectEntity": target,
                "Relation": "awardWonBy",
                "candidate": candidate,
                "gate_label": bool(row["gate_label"]),
                "choices": choices,
                "variant": VIEWS[sample_index],
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(messages, sort_keys=True).encode()
                ).hexdigest(),
                "messages": messages,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Released-train reverse award-title discrimination gate",
        "source_gate": str(args.gate_pack),
        "source_pairs": len(source),
        "requests": len(requests),
        "views": list(VIEWS),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
