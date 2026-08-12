#!/usr/bin/env python3
"""Export closed-book Wikidata QID resolution requests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


SYSTEM = """Resolve the named entity from internal model memory only.
Do not answer the downstream factual relation. Do not use tools, retrieval, web search, or external sources.
Return JSON only with this exact schema:
{"qid":"Q123", "canonical_name":"", "entity_type":"", "confidence":"high|medium|low"}
The qid must be one Wikidata Q identifier. Use an empty qid when it is not specifically remembered. Do not guess a plausible number."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relations", default="hasArea,hasCapacity,personHasCityOfDeath")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    args = parser.parse_args()

    relations = [value.strip() for value in args.relations.split(",") if value.strip()]
    requests = []
    for relation in relations:
        relation_rows = [row for row in read_jsonl(args.input) if row["Relation"] == relation]
        selected = relation_rows[args.offset :]
        if args.limit:
            selected = selected[: args.limit]
        for position, row in enumerate(selected, start=args.offset + 1):
            subject = row["SubjectEntity"]
            messages = [
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"SubjectEntity: {subject}\n"
                        f"Downstream relation (do not answer): {relation}\n"
                        "Recall the exact Wikidata item identifier for this subject. JSON only."
                    ),
                },
            ]
            requests.append(
                {
                    "request_id": f"{relation}-{position:03d}-qid",
                    "row_index": position,
                    "sample_index": 0,
                    "SubjectEntity": subject,
                    "Relation": relation,
                    "mode": "qid_resolution_only",
                    "model": args.model,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "prompt_sha256": hashlib.sha256(
                        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
                    ).hexdigest(),
                    "messages": messages,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Closed-book same-model QID resolution; no relation labels are rendered.",
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "relations": relations,
        "offset": args.offset,
        "limit": args.limit,
        "request_count": len(requests),
        "model": args.model,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
