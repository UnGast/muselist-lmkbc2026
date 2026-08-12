#!/usr/bin/env python3
"""Export same-model death-year/city evidence prompts for train gating."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
FRAMES = {
    "encyclopedia_lead": (
        "Reconstruct the encyclopedia lead and dates for this exact person before filling the record."
    ),
    "obituary_dateline": (
        "Reconstruct an obituary dateline and death sentence; distinguish where death occurred from residence and burial."
    ),
    "chronology": (
        "Reconstruct the final dated event in the person's life chronology and identify its municipality."
    ),
}


def messages(subject: str, instruction: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You reconstruct a closed-book biographical death record using only internal model knowledge. "
                "Do not browse, retrieve, call tools, or use external sources. Output valid JSON only as "
                '{"deceased":true,"death_year":2000,"death_city":"city",'
                '"death_country":"country","evidence_form":"short source-memory cue"}. '
                "Use null for unknown fields. Never infer death city from nationality, birthplace, residence, "
                "workplace, hospital affiliation, or burial place."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Person: {subject}\nMemory frame: {instruction}\n"
                "First decide whether this exact person is deceased. If living or uncertain, set deceased to false "
                "and all death fields to null. Otherwise provide a four-digit death year and the municipality where "
                "death occurred only when both are specifically remembered. death_country is a consistency field, "
                "not a substitute for the city. evidence_form must name the internal source-like memory form, not "
                "invent a quotation. JSON only."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    relation = "personHasCityOfDeath"
    rows = [row for row in read_jsonl(args.input) if row["Relation"] == relation][args.offset:]
    if args.limit:
        rows = rows[:args.limit]
    requests = []
    for row_index, row in enumerate(rows, start=args.offset):
        subject = str(row["SubjectEntity"])
        for sample_index, (frame, instruction) in enumerate(FRAMES.items()):
            prompt = messages(subject, instruction)
            requests.append({
                "request_id": f"death-year-{row_index:03d}-{sample_index:02d}-{frame}-{subject}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": relation,
                "frame": frame,
                "mode": "death_year_evidence",
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 512,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(prompt, ensure_ascii=False, sort_keys=True).encode()
                ).hexdigest(),
                "messages": prompt,
            })
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Released-train-only death-year evidence gate; target labels are absent from prompts.",
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "model": args.model,
        "offset": args.offset,
        "limit": args.limit,
        "frames": FRAMES,
        "request_count": len(requests),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
