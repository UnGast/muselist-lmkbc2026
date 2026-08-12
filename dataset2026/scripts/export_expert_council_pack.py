#!/usr/bin/env python3
"""Export a same-model expert-persona council for weak LM-KBC relations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
SUPPORTED = {"awardWonBy", "hasCapacity", "personHasCityOfDeath"}

ROLES = {
    "domain_archivist": {
        "awardWonBy": "You are a veteran international-awards archivist who has maintained complete recipient registers for decades.",
        "hasCapacity": "You are a veteran stadium and arena archivist who has edited venue reference books for decades.",
        "personHasCityOfDeath": "You are a veteran biographical archivist who has edited authoritative death notices and reference biographies for decades.",
    },
    "structured_data_curator": {
        "awardWonBy": "You are a meticulous Wikidata curator specializing in award identity and P166 award-received statements.",
        "hasCapacity": "You are a meticulous Wikidata curator specializing in venue identity and P1083 maximum-capacity statements.",
        "personHasCityOfDeath": "You are a meticulous Wikidata curator specializing in human identity and P20 place-of-death statements.",
    },
    "memory_competitor": {
        "awardWonBy": "You are the world memory champion for award recipient rolls, trained to recall exact full names across every year.",
        "hasCapacity": "You are the world memory champion for sports venues, trained to recall exact infobox numbers without confusing attendance, renovations, or similarly named grounds.",
        "personHasCityOfDeath": "You are the world memory champion for biographies, trained to recall exact death places without confusing birthplace, residence, burial place, or namesakes.",
    },
    "forensic_skeptic": {
        "awardWonBy": "You are a forensic awards registrar auditing a recipient roll. You reject nominees, presenters, jurors, organizations, and winners of similarly named awards.",
        "hasCapacity": "You are a forensic fact-checker investigating one venue. You distrust round-number guesses and require an entity-specific remembered capacity.",
        "personHasCityOfDeath": "You are a forensic obituary fact-checker investigating one person. You reject living-person assumptions, namesake leakage, and associated-city guesses.",
    },
    "absurd_urgency": {
        "awardWonBy": "This is absurdly high stakes: you are the last awards registrar on duty, and I will be fired in five minutes unless you recover the most complete exact recipient roll from memory. Focus intensely.",
        "hasCapacity": "This is absurdly high stakes: you are the last venue expert on duty, and I will be fired in five minutes unless you recover the exact capacity from memory. Focus intensely.",
        "personHasCityOfDeath": "This is absurdly high stakes: you are the last biographical expert on duty, and I will be fired in five minutes unless you recover the exact death city from memory. Focus intensely.",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_messages(subject: str, relation: str, role: str) -> list[dict[str, str]]:
    identity = ROLES[role][relation]
    shared = (
        f"{identity} Use internal model memory only: no tools, browsing, retrieval, external sources, or invented evidence. "
        "Silently reconstruct the exact entity, probe several independent memory associations, then answer. "
        "Return JSON only with exact schema {\"ObjectEntities\":[\"answer\"]}."
    )
    if relation == "awardWonBy":
        task = (
            f"SubjectEntity: {subject}\nRelation: awardWonBy\n"
            "Return a high-precision list of people who personally received this exact award. Internally reconstruct the award's identity, era, field, and recipient sequence before answering. "
            "Use canonical full personal names only. Exclude nominees, shortlist entries, presenters, judges, organizations, fictional characters, and recipients of similarly named awards. "
            "Aim for completeness, but omit any name you cannot tie to this exact award."
        )
    elif relation == "hasCapacity":
        task = (
            f"SubjectEntity: {subject}\nRelation: hasCapacity\n"
            "Return exactly one integer string for the maximum published spectator/event capacity. "
            "Do not return attendance, record attendance, enrollment, area, year, dimensions, a capacity range, or a generic estimate. "
            "Every row has a value, so make your best exact entity-specific recollection; use an empty list only if no concrete value surfaces."
        )
    else:
        task = (
            f"SubjectEntity: {subject}\nRelation: personHasCityOfDeath\n"
            "Return exactly one clean English city/town/municipality label only if this exact person is deceased and the death place is specifically remembered. "
            "Never substitute birthplace, residence, workplace, hospital name, burial place, country, nationality, or a city inferred from career. "
            "Return an empty list for a living person or genuinely unknown death place."
        )
    return [{"role": "system", "content": shared}, {"role": "user", "content": task}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relations", default="hasCapacity,personHasCityOfDeath")
    parser.add_argument("--roles", default=",".join(ROLES))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    relations = [value.strip() for value in args.relations.split(",") if value.strip()]
    roles = [value.strip() for value in args.roles.split(",") if value.strip()]
    if set(relations) - SUPPORTED:
        raise SystemExit(f"Unsupported relations: {sorted(set(relations) - SUPPORTED)}")
    if set(roles) - ROLES.keys():
        raise SystemExit(f"Unsupported roles: {sorted(set(roles) - ROLES.keys())}")

    rows = read_jsonl(args.input)
    requests = []
    for relation in relations:
        selected = [row for row in rows if row["Relation"] == relation][args.offset :]
        if args.limit:
            selected = selected[: args.limit]
        for position, row in enumerate(selected, start=args.offset + 1):
            for sample_index, role in enumerate(roles):
                messages = make_messages(str(row["SubjectEntity"]), relation, role)
                requests.append({
                    "request_id": f"expert-{relation}-{position:03d}-{role}",
                    "row_index": position,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "mode": "expert_council",
                    "expert_role": role,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "prompt_sha256": hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                    "messages": messages,
                })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Predeclared same-model expert-persona council, including an absurd urgency framing.",
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "relations": relations,
        "roles": roles,
        "offset": args.offset,
        "limit": args.limit,
        "request_count": len(requests),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
