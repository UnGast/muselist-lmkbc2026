#!/usr/bin/env python3
"""Export train-gated structured evidence prompts for weak LM-KBC relations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
AWARD_ERAS = [
    ("pre_1950", "before 1950"),
    ("1950_1979", "from 1950 through 1979"),
    ("1980_1999", "from 1980 through 1999"),
    ("2000_2009", "from 2000 through 2009"),
    ("2010_present", "from 2010 through the present"),
]
DEATH_FRAMES = {
    "vital_record": "Reconstruct a vital-record style row and contrast birthplace with place of death.",
    "final_event": "Reconstruct the person's final illness, accident, or last known event and identify the city where death occurred, not burial or residence.",
    "obituary_header": "Recall an obituary-header style birth-place and death-place pair; keep unknown fields null rather than guessing.",
}
CAPACITY_FRAMES = {
    "configuration_table": "Separate permanent normal, current, seated, event, temporary, and historical-maximum configurations.",
    "venue_history": "Reconstruct the venue's opening and renovation timeline and distinguish original from later normal capacity.",
    "record_conflict": "Resolve common capacity-record conflicts without averaging or estimating; preserve exact remembered published integers only.",
}


def award_messages(subject: str, era: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book award-recipient records using only internal model knowledge. "
                "Do not browse, retrieve, call tools, use external corpora, or query a knowledge base. "
                "Output valid JSON only as {\"Candidates\":[{\"recipient\":\"canonical name\",\"year\":2000}]}. "
                "Use an empty Candidates array when no exact pair is remembered."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Exact award: {subject}\nTime partition: {era}\n"
                "Enumerate direct recipients whose award year lies only in this partition. "
                "The time partition is a search cue, not evidence. Include a recipient only when both exact-award membership "
                "and a four-digit year are remembered. Exclude nominees, presenters, jurors, related awards, predecessor or "
                "successor awards, countries, explanations, and duplicate aliases. Return up to 80 recipient-year pairs. JSON only."
            ),
        },
    ]


def death_messages(subject: str, frame: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You reconstruct one closed-book biographical record using only internal model knowledge. Do not browse, "
                "retrieve, call tools, or use an external source. Output valid JSON only with keys status, birth_city, "
                "death_city, death_country, burial_city. Values are strings or null; status is deceased, living, or unknown. "
                "Never infer a city from nationality, residence, hospital affiliation, or burial place."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Person: {subject}\nAudit frame: {frame}\n"
                "Fill the slots independently. death_city must be the municipality where death occurred. Distinguish it from "
                "birth_city, death_country, residence, hospital name, and burial_city. If the person is living or the city is not "
                "specifically remembered, use null. JSON only."
            ),
        },
    ]


def capacity_messages(subject: str, frame: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You reconstruct one closed-book venue-capacity record using only internal model knowledge. Do not browse, "
                "retrieve, call tools, estimate, or calculate. Output valid JSON only with integer-or-null keys "
                "normal_capacity, current_capacity, original_capacity, historical_maximum, benchmark_candidate."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Venue: {subject}\nAudit frame: {frame}\n"
                "Recall exact published spectator capacities and keep configurations separate. Exclude attendance, pitch area, "
                "population, rounded guesses, and temporary expansion unless historical_maximum explicitly applies. "
                "benchmark_candidate is the single exact value most likely meant by an unqualified maximum spectator-capacity "
                "knowledge-base property. Use null for every unremembered field. JSON only."
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "official_release_20260808" / "train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--relations",
        default="awardWonBy,personHasCityOfDeath,hasCapacity",
        help="Comma-separated subset of awardWonBy,personHasCityOfDeath,hasCapacity.",
    )
    parser.add_argument("--offset", type=int, default=5, help="Offset for capacity/death rows only.")
    parser.add_argument("--limit", type=int, default=20, help="Limit for capacity/death rows; zero means all remaining.")
    args = parser.parse_args()

    relations = {item.strip() for item in args.relations.split(",") if item.strip()}
    allowed = {"awardWonBy", "personHasCityOfDeath", "hasCapacity"}
    if not relations or not relations <= allowed:
        raise SystemExit(f"relations must be a non-empty subset of {sorted(allowed)}")

    rows = read_jsonl(args.input)
    requests: list[dict[str, object]] = []
    if "awardWonBy" in relations:
        for row in rows:
            if row["Relation"] != "awardWonBy":
                continue
            for frame_index, (frame_id, era) in enumerate(AWARD_ERAS):
                requests.append({
                    "request_id": f"award-era-{frame_index:02d}-{row['SubjectEntity']}",
                    "SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy",
                    "mode": "award_era_partition", "frame": frame_id, "model": args.model,
                    "temperature": 0.2, "max_tokens": 8192, "messages": award_messages(str(row["SubjectEntity"]), era),
                })

    for relation, frames, builder in (
        ("personHasCityOfDeath", DEATH_FRAMES, death_messages),
        ("hasCapacity", CAPACITY_FRAMES, capacity_messages),
    ):
        if relation not in relations:
            continue
        relation_rows = [row for row in rows if row["Relation"] == relation][args.offset:]
        if args.limit:
            relation_rows = relation_rows[:args.limit]
        for row_index, row in enumerate(relation_rows, start=args.offset):
            for frame_index, (frame_id, instruction) in enumerate(frames.items()):
                requests.append({
                    "request_id": f"{relation}-{row_index:03d}-{frame_index:02d}-{frame_id}",
                    "SubjectEntity": row["SubjectEntity"], "Relation": relation,
                    "mode": "structured_relation_evidence", "frame": frame_id, "model": args.model,
                    "temperature": 0.0, "max_tokens": 1024,
                    "messages": builder(str(row["SubjectEntity"]), instruction),
                })

    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Structured evidence pack for train gating or a previously frozen split transfer.",
        "input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output": str(args.output), "model": args.model, "relations": sorted(relations),
        "offset": args.offset, "limit": args.limit,
        "award_eras": AWARD_ERAS, "death_frames": DEATH_FRAMES, "capacity_frames": CAPACITY_FRAMES,
        "request_count": len(requests),
        "guardrail": "No target labels enter prompts; split inputs supply subjects only. No retrieval or external facts.",
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
