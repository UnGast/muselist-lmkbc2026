#!/usr/bin/env python3
"""Export same-model verification calls for generated award-recipient candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


FRAMES = [
    (
        "exact_membership",
        "Retain a name only if you specifically remember that entity as an official recipient "
        "of this exact named award. Remove nominees, presenters, related-award winners, and "
        "people who are merely plausible or famous in the field.",
    ),
    (
        "counterexample_audit",
        "Try to disprove each proposed membership by checking for award-name confusion, a "
        "different institution, nomination-only status, or fame-based guessing. Return only "
        "the candidates that survive this strict exact-award audit.",
    ),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()

    requests = []
    award_rows = [row for row in read_jsonl(args.candidates) if row["Relation"] == "awardWonBy"]
    for row_index, row in enumerate(award_rows, start=1):
        subject = str(row["SubjectEntity"])
        candidates = canonical_objects(row)
        candidate_json = json.dumps(candidates, ensure_ascii=False)
        for sample_index, (frame, instruction) in enumerate(FRAMES):
            requests.append({
                "request_id": f"award-verify-{row_index:03d}-{sample_index:02d}-{frame}-{subject}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "awardWonBy",
                "mode": f"award_candidate_verify_{frame}",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "candidate_count": len(candidates),
                "candidate_source": str(args.candidates),
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a closed-book verifier for knowledge-base facts. Use only "
                            "internal model knowledge; no web, retrieval, tools, or external facts. "
                            "You may only remove items from the supplied candidate list and must not "
                            "add or rename anything. Return valid JSON only with schema "
                            '{"ObjectEntities": ["retained candidate"]}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Exact award: {subject}\n"
                            f"Generated candidate recipients: {candidate_json}\n\n"
                            f"Verification rule: {instruction}\n"
                            "Preserve the supplied spelling for every retained item. JSON only."
                        ),
                    },
                ],
            })

    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Train-gated same-model verification of generated award candidates.",
        "candidates": str(args.candidates),
        "candidates_sha256": sha256(args.candidates),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "frames": [name for name, _ in FRAMES],
        "award_rows": len(award_rows),
        "request_count": len(requests),
        "constraint": "Verifier can only remove exact strings emitted by the generator.",
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
