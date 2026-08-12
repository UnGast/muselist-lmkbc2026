#!/usr/bin/env python3
"""Build relation-answer prompts from saved same-model identity resolutions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import read_jsonl, write_jsonl


SYSTEM = """You construct closed-book knowledge-base entries using only internal model knowledge.
The supplied identity record was produced by the same model without tools or retrieval. Treat it only as a tentative alias hint: verify it against your own memory and ignore it when inconsistent.
Return valid JSON only with this exact schema: {"ObjectEntities": ["answer 1"]}.
Use an empty array when the exact answer is not remembered. Do not explain."""


def parse_identity(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(raw[start : end + 1])
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def capacity_prompt(subject: str, identity: dict[str, Any]) -> str:
    return f"""SubjectEntity: {subject}
Relation: hasCapacity
Tentative same-model identity record: {json.dumps(identity, ensure_ascii=False, sort_keys=True)}

Return one integer string: the official or commonly listed maximum spectator capacity of the exact venue.
Use aliases and location only to disambiguate. Do not return attendance, temporary layouts, population, dimensions, cost, year, ranges, commas, or units.
Do not infer a capacity from venue type or use a generic round guess. If the identity is wrong or the exact capacity is not specifically remembered, return an empty list.
JSON only."""


def death_city_prompt(subject: str, identity: dict[str, Any]) -> str:
    return f"""SubjectEntity: {subject}
Relation: personHasCityOfDeath
Tentative same-model identity record: {json.dumps(identity, ensure_ascii=False, sort_keys=True)}

Return one city string only when you specifically remember the exact person's city of death.
Use aliases, occupation/type, and location only to disambiguate the person. Verify the identity against your own memory and ignore inconsistent hints.
If the person is living, the identity is wrong, death status is unknown, or only a country/region/place other than a city is remembered, return an empty list.
Do not infer a city from nationality, residence, workplace, burial place, hospital affiliation, or birthplace.
JSON only."""


PROMPTS = {
    "hasCapacity": capacity_prompt,
    "personHasCityOfDeath": death_city_prompt,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    requests = []
    for row in read_jsonl(args.responses):
        relation = row["Relation"]
        if relation not in PROMPTS:
            raise SystemExit(f"Unsupported relation for this gate: {relation}")
        identity = parse_identity(str(row.get("raw", "")))
        requests.append(
            {
                "request_id": row["request_id"],
                "row_index": row["row_index"],
                "sample_index": 0,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": relation,
                "mode": "answer_from_same_model_identity",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "identity_record": identity,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": PROMPTS[relation](row["SubjectEntity"], identity)},
                ],
            }
        )

    write_jsonl(args.output, requests)
    manifest = {
        "identity_responses": str(args.responses),
        "output": str(args.output),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "guardrail": "Uses only a same-model closed-book identity record; no tools, retrieval, or external facts.",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests to {args.output}")


if __name__ == "__main__":
    main()
