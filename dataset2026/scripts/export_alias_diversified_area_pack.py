#!/usr/bin/env python3
"""Export area prompts diversified by saved same-model identity aliases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from export_answer_from_resolution_pack import parse_identity
from lmkbc_utils import read_jsonl, write_jsonl


CUE_TYPES = ("original", "canonical", "alias_1", "alias_2")

SYSTEM = """You construct a closed-book geographic knowledge-base entry using only internal model knowledge.
The query cue was produced by the same model in an earlier identity-only call. Treat it as tentative: ignore it if it does not denote the original exact entity.
Do not browse, retrieve, use tools, infer from entity type, or use external sources.
Return valid JSON only as {"ObjectEntities":["number"]}. Return an empty list unless the exact total area in square kilometers is specifically remembered."""


def normalized(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def cue_values(subject: str, identity: dict[str, Any]) -> list[tuple[str, str, bool]]:
    canonical = str(identity.get("canonical_english_name") or identity.get("canonical_name") or "").strip()
    raw_aliases = identity.get("aliases")
    aliases = list(raw_aliases) if isinstance(raw_aliases, list) else []
    aliases.extend(
        [
            identity.get("native_or_local_name", ""),
            identity.get("alternate_english_name", ""),
        ]
    )
    distinct = []
    seen = {normalized(subject), normalized(canonical)}
    for value in aliases:
        alias = str(value).strip()
        key = normalized(alias)
        if not key or key in seen:
            continue
        seen.add(key)
        distinct.append(alias)

    canonical_cue = canonical or subject
    alias_1 = distinct[0] if distinct else subject
    alias_2 = distinct[1] if len(distinct) > 1 else canonical_cue
    return [
        ("original", subject, False),
        ("canonical", canonical_cue, not bool(canonical)),
        ("alias_1", alias_1, not bool(distinct)),
        ("alias_2", alias_2, len(distinct) <= 1),
    ]


def prompt(subject: str, cue_type: str, cue: str, identity: dict[str, Any]) -> str:
    entity_type = str(identity.get("entity_type") or "").strip()
    location = str(identity.get("location") or "").strip()
    return f"""Original SubjectEntity: {subject}
Relation: hasArea
Tentative cue type: {cue_type}
Tentative alternate query name: {cue}
Tentative entity type: {entity_type}
Tentative disambiguating location: {location}

Use the alternate name only to activate or disambiguate memory for the original exact entity. Return one numeric string for its commonly listed total area in square kilometers.
Do not return land-only area, water-only area, population, length, elevation, a range, commas, or units. Do not estimate from type or location. If the cue is wrong or the exact value is not remembered, return an empty list.
JSON only."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("identity_responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=160)
    args = parser.parse_args()

    requests = []
    fallback_counts = {cue_type: 0 for cue_type in CUE_TYPES}
    for row in read_jsonl(args.identity_responses):
        if row.get("Relation") != "hasArea":
            raise SystemExit(f"Expected hasArea, found {row.get('Relation')}")
        identity = parse_identity(str(row.get("raw", "")))
        subject = str(row["SubjectEntity"])
        for sample_index, (cue_type, cue, fallback) in enumerate(cue_values(subject, identity)):
            fallback_counts[cue_type] += int(fallback)
            requests.append(
                {
                    "request_id": f"{row['row_index']:05d}-{sample_index:03d}-hasArea-{cue_type}-{subject}",
                    "row_index": row["row_index"],
                    "sample_index": sample_index,
                    "SubjectEntity": subject,
                    "Relation": "hasArea",
                    "mode": "area_alias_diversified_recall",
                    "cue_type": cue_type,
                    "query_cue": cue,
                    "cue_fallback": fallback,
                    "identity_record": identity,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt(subject, cue_type, cue, identity)},
                    ],
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "identity_responses": str(args.identity_responses),
        "output": str(args.output),
        "relation": "hasArea",
        "cue_types": list(CUE_TYPES),
        "fallback_counts": fallback_counts,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "subject_count": len(requests) // len(CUE_TYPES),
        "guardrail": (
            "Uses only identity fields produced by the same closed-book Gemma model; no labels, retrieval, "
            "external facts, fine-tuning, extra model, or provider fallback."
        ),
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests to {args.output}; fallback counts: {fallback_counts}")


if __name__ == "__main__":
    main()
