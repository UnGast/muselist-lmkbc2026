#!/usr/bin/env python3
"""Export one closed-book residual-recall round for award recipients."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import ROOT, canonical_objects, read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
SYSTEM = """You are a closed-book knowledge-base construction system.
Use only internal model knowledge. Do not use search, retrieval, tools, external corpora, or a knowledge-base lookup.
Return valid JSON only with schema {"ObjectEntities":["recipient 1","recipient 2"]}.
Return only additional recipients not already supplied. Return an empty array if none are specifically remembered."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, object]) -> tuple[str, str]:
    return str(row["SubjectEntity"]), str(row["Relation"])


def prompt(subject: str, known: list[str], round_index: int) -> str:
    known_json = json.dumps(known, ensure_ascii=False)
    return f"""SubjectEntity: {subject}
Relation: awardWonBy
Residual-recall round: {round_index}
Already recalled recipients: {known_json}

Recall additional direct recipients of this exact award that are absent from the supplied list.
Search your internal memory for omissions across the award's complete history, including early and recent recipients.
Do not repeat supplied names or aliases of them. Do not include nominees, presenters, honorees of related awards,
category labels, years, explanations, or guesses. Prefer precision, but return every additional recipient you
specifically remember. Use canonical concise names. JSON only."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--known-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()

    known_by_key = {key(row): canonical_objects(row) for row in read_jsonl(args.known_predictions)}
    rows = [row for row in read_jsonl(args.input) if row["Relation"] == "awardWonBy"]
    requests = []
    for row_index, row in enumerate(rows):
        subject = str(row["SubjectEntity"])
        known = known_by_key.get((subject, "awardWonBy"), [])
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt(subject, known, args.round)},
        ]
        requests.append({
            "request_id": f"{row_index:05d}-000-awardWonBy-{subject}-residual-{args.round}",
            "row_index": row_index,
            "sample_index": 0,
            "SubjectEntity": subject,
            "Relation": "awardWonBy",
            "mode": "award_residual_recall",
            "round": args.round,
            "known_count": len(known),
            "known_sha256": hashlib.sha256(json.dumps(known, ensure_ascii=False).encode()).hexdigest(),
            "model": args.model,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "messages": messages,
        })

    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Train-gated same-model residual recall of award recipients.",
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "known_predictions": str(args.known_predictions),
        "known_predictions_sha256": sha256(args.known_predictions),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "round": args.round,
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "guardrail": "No target labels, retrieval, external facts, second model, or validation/test data.",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
