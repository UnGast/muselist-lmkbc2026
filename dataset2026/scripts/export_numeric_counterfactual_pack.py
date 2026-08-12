#!/usr/bin/env python3
"""Export same-model numeric correction prompts seeded by saved predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


FRAMES = {
    "counter_anchor": (
        "Treat the draft values as potentially misleading anchors. Independently recall the exact published fact, "
        "then correct the draft."
    ),
    "source_conflict": (
        "Resolve a disagreement between a Wikipedia infobox, a Wikidata statement, and an official profile from "
        "memorized knowledge. Prefer a source-like exact value over a rounded estimate."
    ),
    "temporal_semantics": (
        "Distinguish current, historical, land-only, total-area, temporary, and event-configuration values as "
        "applicable. Return values that could be the benchmark's canonical fact."
    ),
    "latent_record": (
        "Silently reconstruct the entity's database record and relevant property before answering. Do not infer "
        "from the entity type, country, or typical magnitude."
    ),
}


def relation_instruction(relation: str) -> str:
    if relation == "hasCapacity":
        return "Return normal spectator/event capacity as a bare number, not pitch area, attendance, or temporary expansion."
    return "Return total area in square kilometres as a bare number, not land area in another unit or population."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relations", default="hasArea,hasCapacity")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument(
        "--frames",
        default=",".join(FRAMES),
        help="Comma-separated subset of the predeclared correction frames.",
    )
    args = parser.parse_args()

    relations = [item.strip() for item in args.relations.split(",") if item.strip()]
    allowed = {"hasArea", "hasCapacity"}
    if not relations or any(relation not in allowed for relation in relations):
        raise SystemExit("relations must be a non-empty subset of hasArea,hasCapacity")
    frames = [item.strip() for item in args.frames.split(",") if item.strip()]
    unknown_frames = set(frames) - set(FRAMES)
    if not frames or unknown_frames:
        raise SystemExit(f"frames must be a non-empty subset of {list(FRAMES)}")
    source_rows = read_jsonl(args.input)
    baseline = {(row["SubjectEntity"], row["Relation"]): row for row in read_jsonl(args.baseline)}
    requests = []
    for relation in relations:
        rows = [row for row in source_rows if row["Relation"] == relation][args.offset :]
        if args.limit:
            rows = rows[: args.limit]
        for local_index, row in enumerate(rows, start=args.offset + 1):
            key = (row["SubjectEntity"], relation)
            draft = canonical_objects(baseline.get(key, {}))
            for frame_index, frame in enumerate(frames, start=1):
                instruction = FRAMES[frame]
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You perform closed-book factual error correction using only internal model knowledge. "
                            "Do not browse, retrieve, call tools, or estimate. Output valid JSON only as "
                            '{"ObjectEntities":["candidate 1","candidate 2"]}. Return at most three distinct numeric '
                            "candidates in descending confidence, or an empty list if no exact value is remembered."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"SubjectEntity: {row['SubjectEntity']}\nRelation: {relation}\n"
                            f"Untrusted draft candidates: {json.dumps(draft)}\n"
                            f"Audit frame: {instruction}\n{relation_instruction(relation)}\n"
                            "The draft is evidence of what another attempt guessed, not a fact. Return only corrected JSON."
                        ),
                    },
                ]
                requests.append(
                    {
                        "request_id": f"{relation}-{local_index:03d}-{frame_index:02d}-{frame}",
                        "SubjectEntity": row["SubjectEntity"],
                        "Relation": relation,
                        "mode": "numeric_counterfactual_correction",
                        "frame": frame,
                        "untrusted_draft": draft,
                        "model": args.model,
                        "temperature": 0.0,
                        "max_tokens": 128,
                        "messages": messages,
                    }
                )
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Train-only same-model counter-anchored candidate-generation gate.",
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "baseline": str(args.baseline),
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "relations": relations,
        "frames": frames,
        "offset": args.offset,
        "limit": args.limit,
        "model": args.model,
        "request_count": len(requests),
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
