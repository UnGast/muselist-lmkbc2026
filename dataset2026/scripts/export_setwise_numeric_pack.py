#!/usr/bin/env python3
"""Export comparative, set-wise numeric LM-KBC prompt packs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from lmkbc_utils import parse_float, read_jsonl, write_jsonl


RELATION_GUIDANCE = {
    "hasArea": (
        "Return the commonly listed total area in square kilometres. Distinguish islands, countries, lakes, "
        "and administrative units. Compare the entities to catch unit or scale mistakes."
    ),
    "hasCapacity": (
        "Return the commonly listed spectator capacity as a plain number. Distinguish stadium type, era, and "
        "location. Compare the venues to catch implausible scale or generic round-number guesses."
    ),
}


def messages(relation: str, subjects: list[str], anchors: list[tuple[str, str]]) -> list[dict[str, str]]:
    numbered = "\n".join(f"{index + 1}. {subject}" for index, subject in enumerate(subjects))
    anchor_block = ""
    if anchors:
        rendered = "\n".join(f"- {subject}: {value}" for subject, value in anchors)
        anchor_block = (
            "Released-training calibration anchors (examples only; do not copy their values):\n"
            f"{rendered}\n\n"
        )
    return [
        {
            "role": "system",
            "content": (
                "You perform closed-book comparative knowledge-base completion using only internal model knowledge. "
                "Do not browse, retrieve, use tools, or invent external evidence. First compare all entities silently "
                "for type and plausible scale, then answer each independently. Output valid JSON only as an array of "
                'objects with schema [{"SubjectEntity":"exact input","ObjectEntities":["value"]}]. Preserve every '
                "input subject exactly and in order. Use an empty list when the exact value is not remembered."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Relation: {relation}\n"
                f"Task: {RELATION_GUIDANCE[relation]}\n"
                "Do not copy one entity's value to another. Do not return ranges, prose, units, approximations, or "
                "multiple guesses. Return one exact value or an empty list for every subject.\n\n"
                f"{anchor_block}"
                f"Subjects:\n{numbered}"
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=sorted(RELATION_GUIDANCE), required=True)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--anchor-input", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--anchor-offset", type=int, default=0)
    parser.add_argument("--anchor-count", type=int, default=0)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == args.relation]
    rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]
    target_subjects = {str(row["SubjectEntity"]) for row in rows}
    anchor_candidates = [
        row
        for row in read_jsonl(args.anchor_input)
        if row.get("Relation") == args.relation and str(row["SubjectEntity"]) not in target_subjects
    ][args.anchor_offset :]
    numeric_anchors = []
    for row in anchor_candidates:
        values = row.get("ObjectEntities", [])
        if not values:
            continue
        first = values[0]
        if isinstance(first, list):
            first = first[0] if first else None
        value = parse_float(first)
        if value is not None:
            numeric_anchors.append((value, str(row["SubjectEntity"]), str(first)))
    numeric_anchors.sort()
    anchors = []
    if args.anchor_count and numeric_anchors:
        positions = [
            round(index * (len(numeric_anchors) - 1) / max(1, args.anchor_count - 1))
            for index in range(args.anchor_count)
        ]
        anchors = [(numeric_anchors[position][1], numeric_anchors[position][2]) for position in positions]
    if args.rounds < 1:
        raise SystemExit("--rounds must be at least 1")
    indexed_rows = list(enumerate(rows, start=args.offset))
    coprime_steps = [step for step in range(1, max(2, len(rows))) if math.gcd(step, len(rows)) == 1]
    requests = []
    batch_number = 0
    for round_index in range(args.rounds):
        step = coprime_steps[round_index % len(coprime_steps)]
        start_offset = round_index % len(rows)
        ordered = [indexed_rows[(start_offset + position * step) % len(rows)] for position in range(len(rows))]
        for start in range(0, len(ordered), args.batch_size):
            batch_number += 1
            batch = ordered[start : start + args.batch_size]
            source_indices = [source_index for source_index, _ in batch]
            subjects = [str(row["SubjectEntity"]) for _, row in batch]
            requests.append({
                "request_id": f"setwise-{args.relation}-r{round_index:02d}-b{start // args.batch_size:03d}",
                "row_index": batch_number,
                "sample_index": round_index,
                "round_index": round_index,
                "permutation_step": step,
                "SubjectEntity": f"setwise round {round_index + 1} batch {start // args.batch_size + 1}",
                "Relation": args.relation,
                "subjects": subjects,
                "anchors": [{"SubjectEntity": subject, "value": value} for subject, value in anchors],
                "source_row_indices": source_indices,
                "mode": "setwise_comparative_numeric",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": messages(args.relation, subjects, anchors),
            })

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "relation": args.relation,
        "batch_size": args.batch_size,
        "rounds": args.rounds,
        "limit": args.limit,
        "offset": args.offset,
        "anchor_input": str(args.anchor_input),
        "anchor_offset": args.anchor_offset,
        "anchor_count": args.anchor_count,
        "anchors": [{"SubjectEntity": subject, "value": value} for subject, value in anchors],
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "subject_occurrences": sum(len(request["subjects"]) for request in requests),
        "subject_count": len(rows),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(requests)} batches / {manifest['subject_occurrences']} subject occurrences "
        f"({manifest['subject_count']} unique) to {args.output}"
    )


if __name__ == "__main__":
    main()
