#!/usr/bin/env python3
"""Export an award-title-blind identity/novelty gate for residual candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl


def similarity(left: str, right: str) -> tuple[float, float, str]:
    left_norm = normalize_string(left)
    right_norm = normalize_string(right)
    left_tokens = set(re.findall(r"[a-z0-9]+", left_norm))
    right_tokens = set(re.findall(r"[a-z0-9]+", right_norm))
    union = left_tokens | right_tokens
    token_score = len(left_tokens & right_tokens) / len(union) if union else 0.0
    char_score = SequenceMatcher(None, left_norm, right_norm).ratio()
    return (max(token_score, char_score), token_score, right_norm)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-source-support", type=int, default=5)
    parser.add_argument("--shortlist", type=int, default=8)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()

    base = {
        row["SubjectEntity"]: canonical_objects(row)
        for row in read_jsonl(args.base)
        if row.get("Relation") == "awardWonBy"
    }
    candidates = [
        row for row in read_jsonl(args.audit)
        if row["kind"] != "exact_base_string"
        and int(row.get("source_support", 0)) >= args.min_source_support
    ]
    requests = []
    for index, row in enumerate(candidates, 1):
        candidate = str(row["candidate"])
        subject = str(row["SubjectEntity"])
        ranked = sorted(
            base.get(subject, []),
            key=lambda value: similarity(candidate, value),
            reverse=True,
        )
        if args.shortlist > 0:
            ranked = ranked[: args.shortlist]
        system = (
            "Resolve whether one proposed name denotes the same real person or entity as any name in a reference "
            "list. This is pure identity resolution: do not infer from awards, honors, list membership, fame, or "
            "plausibility. Account for initials, middle names, married names, transliteration, diacritics, titles, "
            "regnal names, and common aliases, but do not merge distinct people who merely share a surname. Return "
            "valid JSON only as {\"same_entity\":true|false,\"matching_reference\":string|null}. Set true only "
            "when specifically confident the proposed name and one exact reference name are the same entity."
        )
        user = (
            f"Proposed name: {candidate}\n"
            f"Reference names: {json.dumps(ranked, ensure_ascii=False)}"
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        requests.append({
            "request_id": f"award-entity-novelty-{index:03d}",
            "SubjectEntity": subject,
            "Relation": "awardWonBy",
            "candidate": candidate,
            "source_support": row["source_support"],
            "oracle_kind": row["kind"],
            "reference_names": ranked,
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
            "messages": messages,
        })

    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Award-title-blind entity novelty gate on released train only",
        "audit": str(args.audit),
        "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(),
        "base": str(args.base),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "min_source_support": args.min_source_support,
        "shortlist": args.shortlist,
        "requests": len(requests),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "predeclared_gate": (
            "Treat same_entity=false as novel; require novel precision >=0.80 and recall >=0.60 for "
            "new_gold_entity versus alias_of_covered_gold_entity on candidates that the independent honors gate accepts"
        ),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
