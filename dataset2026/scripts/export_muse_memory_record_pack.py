#!/usr/bin/env python3
"""Export same-model closed-book memory-record requests for weak relations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
SUPPORTED = {"hasCapacity", "personHasCityOfDeath"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def messages(subject: str, relation: str) -> list[dict[str, str]]:
    shared = (
        "Use internal model memory only. Do not browse, retrieve, call tools, or use "
        "external sources. Reconstruct the exact named entity before recalling the "
        "requested property. JSON only; do not invent evidence."
    )
    if relation == "hasCapacity":
        task = f"""SubjectEntity: {subject}
Relation: hasCapacity

Build a memory record for this exact venue. Distinguish it from similarly named venues.
Independently check four memory forms: an encyclopedia infobox, a Wikidata-style P1083
maximum-capacity statement, a venue/team description, and historical configuration or
renovation wording. A memory form may be unknown. Capacity means maximum published
spectator/event capacity, not attendance, enrollment, area, year, dimensions, or a
generic venue-size estimate.

Return exactly this JSON shape:
{{"canonical_name":"","location":"","venue_type":"","sport_or_use":"",
"aliases":[],"memory_checks":[{{"frame":"infobox","value":"","confidence":"high|medium|low|unknown"}},
{{"frame":"P1083","value":"","confidence":"high|medium|low|unknown"}},
{{"frame":"venue_description","value":"","confidence":"high|medium|low|unknown"}},
{{"frame":"history","value":"","confidence":"high|medium|low|unknown"}}],
"candidate_values":[]}}
Values and candidates must be integer strings. Keep distinct plausible remembered
values; leave fields empty when not remembered."""
    else:
        task = f"""SubjectEntity: {subject}
Relation: personHasCityOfDeath

Build a memory record for this exact person. Distinguish namesakes and decide whether
the person is deceased. Independently check four memory forms: a biography sentence,
an encyclopedia death-place field, obituary wording, and a structured-data P20
statement. Do not substitute birthplace, residence, workplace, burial place, hospital,
country, nationality, or an associated city.

Return exactly this JSON shape:
{{"canonical_name":"","identity_notes":"","deceased":"yes|no|uncertain",
"memory_checks":[{{"frame":"biography","place":"","confidence":"high|medium|low|unknown"}},
{{"frame":"death_place_field","place":"","confidence":"high|medium|low|unknown"}},
{{"frame":"obituary","place":"","confidence":"high|medium|low|unknown"}},
{{"frame":"P20","place":"","confidence":"high|medium|low|unknown"}}],
"candidate_places":[]}}
Keep distinct places only when they arise from a specific remembered death-place fact;
leave fields empty when not remembered."""
    return [{"role": "system", "content": shared}, {"role": "user", "content": task}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--relations", default="hasCapacity,personHasCityOfDeath")
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    relations = {value.strip() for value in args.relations.split(",") if value.strip()}
    unsupported = relations - SUPPORTED
    if unsupported:
        raise SystemExit(f"Unsupported relations: {sorted(unsupported)}")

    requests = []
    relation_indices = {relation: 0 for relation in relations}
    for row in read_jsonl(args.input):
        relation = str(row["Relation"])
        if relation not in relations:
            continue
        relation_indices[relation] += 1
        prompt = messages(str(row["SubjectEntity"]), relation)
        requests.append({
            "request_id": f"memory-record-{relation_indices[relation]:03d}-{relation}-{row['SubjectEntity']}",
            "row_index": relation_indices[relation],
            "sample_index": 0,
            "SubjectEntity": row["SubjectEntity"],
            "Relation": relation,
            "mode": "same_model_memory_record",
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "prompt_sha256": hashlib.sha256(json.dumps(prompt, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "messages": prompt,
        })

    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Target-label-blind same-model closed-book entity/property memory reconstruction.",
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "relations": sorted(relations),
        "request_count": len(requests),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
