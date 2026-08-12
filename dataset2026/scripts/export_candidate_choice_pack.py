#!/usr/bin/env python3
"""Export prompt packs that ask a model to choose among existing candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


def capacity_messages(subject: str, candidates: list[str]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book verifier for sports venue capacity facts. "
                "Use only your internal knowledge and the candidate list supplied by the user. "
                "Output valid JSON only with schema {\"ObjectEntities\": [\"answer\"]}. "
                "Return an empty list if none of the candidates is likely correct."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                "Relation: hasCapacity\n"
                f"Candidate capacity strings: {json.dumps(candidates, ensure_ascii=False)}\n"
                "Choose at most one candidate from the list. Do not invent a new number. "
                "Prefer the standard spectator capacity for the exact venue; ignore city population, attendance records, "
                "floor area, construction cost, or nearby larger venues. If uncertain, return an empty list."
            ),
        },
    ]


def area_messages(subject: str, candidates: list[str]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book verifier for geographic surface-area facts. "
                "Use only your internal knowledge and the candidate list supplied by the user. "
                "Output valid JSON only with schema {\"ObjectEntities\": [\"answer\"]}. "
                "Every output string must be copied exactly from the candidate list. "
                "Return an empty list if none of the candidates is likely correct."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                "Relation: hasArea\n"
                "Unit: square kilometers\n"
                f"Candidate area strings: {json.dumps(candidates, ensure_ascii=False)}\n"
                "Choose at most one candidate from the list. Do not invent a new number. "
                "Prefer the total surface area of the exact island, lake, territory, or country named by the subject. "
                "Ignore population, coastline length, elevation, administrative-region area, or a nearby larger place. "
                "If uncertain, return an empty list."
            ),
        },
    ]


def award_messages(subject: str, candidates: list[str], style: str) -> list[dict[str, str]]:
    if style == "lenient":
        task = (
            "Remove only candidates that are clearly not official recipients of this exact award, clearly belong to a related "
            "but different award, or are malformed/explanatory strings. Keep plausible official recipients when uncertain. "
            "This is a light cleanup pass, not an attempt to make a short high-precision list."
        )
    else:
        task = (
            "Keep only candidates you believe are official recipients of this exact award. "
            "Do not keep nominees, related-award winners, honorary recipients of other institutions, countries, regions, "
            "explanatory phrases, malformed strings, or self-correction text."
        )
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book verifier for award-recipient facts. "
                "Use only your internal knowledge and the candidate list supplied by the user. "
                "Output valid JSON only with schema {\"ObjectEntities\": [\"name 1\", \"name 2\"]}. "
                "Every output string must be copied exactly from the candidate list. "
                "Return an empty list if none of the candidates are likely official recipients."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Candidate recipient strings: {json.dumps(candidates, ensure_ascii=False)}\n"
                f"{task} "
                "Do not add any new names. Preserve the exact candidate spelling for kept names."
            ),
        },
    ]


def deathcity_messages(subject: str, candidates: list[str]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book verifier for biographical death-place facts. "
                "Use only your internal knowledge and the candidate list supplied by the user. "
                "Output valid JSON only with schema {\"ObjectEntities\": [\"city\"]}. "
                "Every output string must be copied exactly from the candidate list. "
                "Return an empty list if none of the candidates is likely the person's city of death."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                "Relation: personHasCityOfDeath\n"
                f"Candidate place strings: {json.dumps(candidates, ensure_ascii=False)}\n"
                "Choose at most one candidate from the list. Keep it only if you believe the person is deceased and this "
                "candidate is the city/town/municipality of death. Do not keep birthplaces, residences, workplaces, "
                "burial places, countries, regions, hospitals, or uncertain guesses. Do not add a new place."
            ),
        },
    ]


def messages_for_row(relation: str, subject: str, candidates: list[str], style: str) -> list[dict[str, str]]:
    if relation == "hasArea":
        return area_messages(subject, candidates)
    if relation == "hasCapacity":
        return capacity_messages(subject, candidates)
    if relation == "awardWonBy":
        return award_messages(subject, candidates, style)
    if relation == "personHasCityOfDeath":
        return deathcity_messages(subject, candidates)
    raise ValueError(f"Unsupported relation for candidate choice: {relation}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity", "awardWonBy", "personHasCityOfDeath"], default="hasCapacity")
    parser.add_argument("--model", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--choice-style", choices=["strict", "lenient"], default="strict")
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row["Relation"] == args.relation]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, start=1):
        candidates = [str(value) for value in row.get("ObjectEntities", [])]
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-{row['Relation']}-{row['SubjectEntity']}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "mode": "candidate_choice",
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "candidate_values": candidates,
                    "messages": messages_for_row(row["Relation"], row["SubjectEntity"], candidates, args.choice_style),
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "relation": args.relation,
        "model": args.model,
        "limit": args.limit,
        "offset": args.offset,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "choice_style": args.choice_style,
        "samples": args.samples,
        "request_count": len(requests),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} requests to {args.output}")


if __name__ == "__main__":
    main()
