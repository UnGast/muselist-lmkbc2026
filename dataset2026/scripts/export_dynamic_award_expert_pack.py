#!/usr/bin/env python3
"""Export a two-stage, subject-specific expert chain for award recipients."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from import_responses_final_json import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
RELATION = "awardWonBy"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def award_rows(path: Path, limit: int) -> list[dict]:
    rows = [row for row in read_jsonl(path) if row.get("Relation") == RELATION]
    return rows[:limit] if limit else rows


def identity_request(row: dict, index: int, model: str) -> dict:
    subject = str(row["SubjectEntity"])
    system = (
        "You resolve ambiguous award identities for a closed-book knowledge-base task. "
        "Do not list, mention, hint at, or guess any recipient. Use internal model memory only. "
        "Return JSON only with keys canonical_award, awarding_body, domain, recipient_entity_type, "
        "date_range, specialist_identity, and disambiguation_warning."
    )
    user = (
        f"Award label: {subject}\n"
        "Build a compact identity card for this exact award. Select a specialist_identity narrowly "
        "matched to its institution, sport, art form, geography, and historical period—not a generic "
        "awards expert. Distinguish similarly named prizes and state whether recipients should be "
        "people, works, teams, or organizations. Do not provide recipient examples."
    )
    prompt = system + "\n" + user
    return {
        "request_id": f"dynamic-award-identity-{index:03d}",
        "row_index": index,
        "sample_index": 0,
        "SubjectEntity": subject,
        "Relation": RELATION,
        "mode": "dynamic_award_identity",
        "model": model,
        "temperature": 0.0,
        "max_tokens": 2048,
        "prompt_sha256": digest(prompt),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }


def answer_request(row: dict, index: int, model: str, identity: str) -> dict:
    subject = str(row["SubjectEntity"])
    system = (
        "Adopt the specialist identity in the supplied award identity card. You are reconstructing "
        "one exact official recipient roll from internal model memory only. No browsing, tools, "
        "retrieval, or invented evidence. Return valid JSON only with exact schema "
        '{"ObjectEntities":["canonical recipient name"]}. '
        "Return an empty list if the identity card reveals a different or unresolved award."
    )
    user = (
        f"Target award label: {subject}\n"
        f"Tentative award identity card from an independent first pass:\n{identity}\n\n"
        "Now act specifically as that card's specialist_identity. Reconstruct the official roll in "
        "chronological blocks, cross-check each candidate against the exact awarding_body and "
        "recipient_entity_type, then output only deduplicated canonical recipient entities. Include "
        "every recipient you genuinely associate with this exact award; exclude nominees, jurors, "
        "presenters, related awards, and merely famous domain figures. Do not output dates or notes."
    )
    prompt = system + "\n" + user
    return {
        "request_id": f"dynamic-award-answer-{index:03d}",
        "row_index": index,
        "sample_index": 0,
        "SubjectEntity": subject,
        "Relation": RELATION,
        "mode": "dynamic_award_specialist",
        "model": model,
        "temperature": 0.15,
        "max_tokens": 8192,
        "identity_card": identity,
        "prompt_sha256": digest(prompt),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("identity", "answer"), required=True)
    parser.add_argument("--identity-responses", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    rows = award_rows(args.input, args.limit)
    requests: list[dict] = []
    if args.stage == "identity":
        requests = [identity_request(row, i, args.model) for i, row in enumerate(rows, 1)]
    else:
        if not args.identity_responses:
            raise SystemExit("--identity-responses is required for answer stage")
        identities = {
            str(row["SubjectEntity"]): raw_content(row).strip()
            for row in read_jsonl(args.identity_responses)
            if not row.get("error") and raw_content(row).strip()
        }
        missing = [str(row["SubjectEntity"]) for row in rows if str(row["SubjectEntity"]) not in identities]
        if missing:
            raise SystemExit(f"Missing identity responses for: {missing}")
        requests = [
            answer_request(row, i, args.model, identities[str(row["SubjectEntity"])])
            for i, row in enumerate(rows, 1)
        ]

    write_jsonl(args.output, requests)
    print(json.dumps({
        "stage": args.stage,
        "input": str(args.input),
        "output": str(args.output),
        "requests": len(requests),
        "model": args.model,
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
