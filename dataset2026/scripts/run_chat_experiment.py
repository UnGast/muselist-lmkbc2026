#!/usr/bin/env python3
"""Run LM-KBC 2026 prompts against an OpenAI-compatible chat endpoint.

Environment:
  LMKBC_API_BASE   e.g. http://localhost:8000/v1 or https://api.openai.com/v1
  LMKBC_API_KEY    optional for local servers, required by most hosted APIs
  LMKBC_MODEL      model name served by the endpoint

This script is endpoint-agnostic so we can use llama.cpp, vLLM, Ollama's
OpenAI-compatible API, or a remote GPU server without changing experiment code.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    aggregate_samples,
    canonical_objects,
    evaluate_matching_predictions,
    format_score_table,
    load_question_templates,
    parse_object_list,
    parse_thresholds,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]

RELATION_INSTRUCTIONS = {
    "countryLandBordersCountry": (
        "Return all currently recognized countries or comparable territories that share a land border "
        "with the subject. Exclude maritime borders. If there are none, return an empty list."
    ),
    "personHasCityOfDeath": (
        "Return only the city where the person died. If the person is living or no city is known, "
        "return an empty list. Do not return a country or region."
    ),
    "hasCapacity": (
        "Return one integer: the maximum spectator capacity of the venue. Use the highest published "
        "capacity if variants exist."
    ),
    "awardWonBy": (
        "Return recipient names for this specific award only. Do not include winners of predecessor "
        "or successor awards unless they also won this exact award."
    ),
    "companyTradesAtStockExchange": (
        "Return the stock exchange names where this company's shares are publicly traded. If the "
        "company is not separately listed, return an empty list."
    ),
    "hasArea": (
        "Return one number: total surface area in square kilometers. For countries use total area, "
        "including inland water."
    ),
}


def endpoint_request(base_url: str, api_key: str, model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}") from exc
    return body["choices"][0]["message"]["content"]


def output_contract(strict: bool = True) -> str:
    if not strict:
        return (
            "Output a JSON object with key ObjectEntities, containing an array of answer strings. "
            "Use an empty array when there is no answer."
        )
    return (
        "Output valid JSON only, with this exact schema: "
        '{"ObjectEntities": ["answer 1", "answer 2"]}. '
        "Use an empty array when there is no answer. Do not include explanation."
    )


def example_block(examples: list[dict[str, Any]]) -> str:
    if not examples:
        return ""
    lines = ["Examples:"]
    for example in examples:
        lines.append(
            json.dumps(
                {
                    "SubjectEntity": example["SubjectEntity"],
                    "Relation": example["Relation"],
                    "ObjectEntities": canonical_objects(example),
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(lines) + "\n"


def direct_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book knowledge-base construction system. "
                "Use only your internal knowledge. No web, no retrieval. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Relation definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
            ),
        },
    ]


def definition_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct KB entries in a closed-book setting. Precision matters: if the answer is "
                "not known, output an empty list rather than guessing. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"Task: predict the complete object set for this subject-relation pair.\n"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Return only objects that satisfy the definition exactly.\n"
            ),
        },
    ]


def nullable_abstain_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct KB entries in a closed-book setting. This relation often has no answer. "
                "A false positive is worse than an empty answer. Return a non-empty list only when you "
                "know the exact answer from memory. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Decision rule:\n"
                "1. If the subject is living, return {\"ObjectEntities\": []}.\n"
                "2. If you only know a country, region, occupation, or likely association, return {\"ObjectEntities\": []}.\n"
                "3. If you are not sure the city is the place of death, return {\"ObjectEntities\": []}.\n"
                "4. Otherwise return exactly one city name.\n"
            ),
        },
    ]


def description_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book knowledge-base construction system. First recall relevant facts "
                "internally, then output only the final JSON object. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Relation definition: {RELATION_INSTRUCTIONS[relation]}\n"
                "Before finalizing, mentally identify the subject and resolve ambiguity. "
                f"Question: {question}\n"
            ),
        },
    ]


def numeric_conservative_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    unit_instruction = (
        "Return exactly one integer spectator capacity. Do not include seats, people, commas, units, ranges, or explanations."
        if relation == "hasCapacity"
        else "Return exactly one surface-area number in square kilometers. Do not include km2, commas, units, ranges, or explanations."
    )
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries. Only answer when you know the value. "
                "A wrong number is worse than an empty answer. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                f"{unit_instruction}\n"
                "If you are unsure, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


AWARD_SLICES = [
    "directly list the best-known recipients",
    "list recipients from earlier decades",
    "list recipients from recent decades",
    "list recipients from North America and Europe",
    "list recipients from outside North America and Europe",
]

AWARD_CONCISE_SLICES = [
    "Return up to 25 of the most certain recipients. Prefer precision over coverage.",
    "Return up to 25 recipients you recall from canonical winner lists. Do not infer.",
    "Return up to 25 prominent recipients from any time period. Skip uncertain names.",
]

AWARD_CANONICAL_SLICES = [
    "Return up to 50 canonical recipient names, ordered from most certain to less certain.",
    "Return canonical recipients from the full history of the award. Favor exact winners over famous plausible names.",
    "Return canonical winners you can recall, including organizations and works when the award is given to them.",
]

AWARD_PRECISION_SLICES = [
    "Return at most 15 recipients you are certain are official winners. Do not try to be complete.",
    "Return at most 15 official recipients from the award's canonical winner list. Skip any doubtful name.",
    "Return at most 15 exact winners, preferring precision and clean entity names over recall.",
]

AWARD_RECALL_SLICES = [
    "Return up to 80 official recipients you can recall from any period. Coverage matters, but each item must be an actual winner.",
    "Return up to 80 canonical winners, including people, organizations, works, or albums when those are the awarded entities.",
    "Return up to 80 official recipients from the full history of the award. Do not include nominees or related-award winners.",
    "Return up to 80 winners from older and recent periods. Use bare entity names only.",
]

AWARD_LONG_PRECISE_SLICES = [
    "Recall the official recipient list chronologically, then output up to 120 names you are confident are actual recipients.",
    "Focus on exact-award winners from authoritative winner-list memory. Prefer many true recipients, but skip plausible celebrities.",
    "For honorary degrees and fellowships, avoid famous global figures unless you specifically remember this institution or society awarded them.",
    "For prizes and medals, include only people, organizations, works, or albums that received this exact named award.",
]

AWARD_ANTI_FAMOUS_SLICES = [
    "Return up to 60 recipients you specifically remember from this exact award's official recipient list.",
    "For honorary degrees, memberships, and fellowships, prioritize institution-specific academics, librarians, scientists, artists, and local honorees over generic world leaders.",
    "Do not include globally famous politicians, activists, billionaires, popes, presidents, or Nobel laureates unless you specifically remember this exact award or institution awarded them.",
]

AWARD_INSTITUTIONAL_SLICES = [
    "If this is an honorary degree, fellowship, membership, order, or institutional honor, recall institution-specific recipients and return up to 90 exact names.",
    "Prioritize recipients that are specifically linked to the named awarding institution or society. Do not fill with generic celebrities or heads of state.",
    "For broad state orders and peace prizes, include only recipients of this exact named honor, not people who received similar national orders or peace awards.",
    "For large fellow lists, return known official members/fellows from the exact society or award title; skip malformed or half-remembered names.",
]

AWARD_ULTRA_PRECISION_SLICES = [
    "Return at most 5 recipients that you strongly remember as official recipients of this exact honor. If none are strongly remembered, return an empty list.",
    "Return only names you would bet are in the official recipient list for this exact award title. At most 5 names; empty list is preferred over guessing.",
    "Act as a precision verifier, not a recall generator. Output up to 5 certain recipients and omit every merely plausible or famous name.",
]


def award_precision_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for award recipients. "
                "Return only official winners of the exact award named by the subject. "
                "Never include explanations, reasoning words, geography notes, years, nominees, or uncertain guesses. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Instruction: {slice_instruction}\n"
                "Hard filters:\n"
                "- Every output string must be a bare entity name.\n"
                "- Do not output words like actually, wait, no, not, unknown, winner list, country, Europe, or North America.\n"
                "- Do not include people who won related awards but not this exact award.\n"
                "- Close the JSON after the last entity name.\n"
                f"Question: Who won the {subject}?\n"
            ),
        },
    ]


def award_recall_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for award recipients. "
                "For this task, recall many official winners while keeping the output clean. "
                "Every output string must be a bare entity name; no years, categories, explanations, or comments. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Instruction: {slice_instruction}\n"
                "Rules:\n"
                "1. Include only recipients of this exact award.\n"
                "2. Do not include predecessor awards, successor awards, nominees, presenters, countries, or explanatory phrases.\n"
                "3. Use one canonical entity name per recipient and avoid duplicates.\n"
                "4. If uncertain about a name, skip it; if certain, include it even if the list is long.\n"
                f"Question: Who won the {subject}?\n"
            ),
        },
    ]


def award_long_precise_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for award-recipient lists. "
                "The goal is high recall without generic famous-name hallucination. "
                "Output bare recipient entity names only, as JSON. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Instruction: {slice_instruction}\n"
                "Hard rules:\n"
                "1. Include only recipients of this exact award title.\n"
                "2. Do not include nominees, presenters, jurors, honorary mentions, related awards, predecessor awards, successor awards, countries, years, or explanations.\n"
                "3. Do not pad the list with generally famous people. If the subject is an honorary degree or membership, famous activists and politicians are wrong unless you remember this exact institution awarded them.\n"
                "4. Use one canonical name per recipient; no duplicate aliases, parentheticals, dates, or categories.\n"
                "5. If a recipient is a work, album, organization, or team, output that entity rather than an associated person.\n"
                f"Question: Which entities have won or received {subject}?\n"
            ),
        },
    ]


def award_anti_famous_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for exact award recipient lists. "
                "Avoid the common failure mode of padding obscure awards with famous unrelated people. "
                "Output bare recipient entity names only, as JSON. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Instruction: {slice_instruction}\n"
                "Hard rules:\n"
                "1. Include only recipients you associate with this exact award title, society, university, or institution.\n"
                "2. Do not infer from fame, field, nationality, ideology, or association with similar awards.\n"
                "3. Do not include nominees, presenters, jurors, related-award winners, countries, years, or explanations.\n"
                "4. Prefer a shorter list of institution-specific names over a long list of plausible celebrities.\n"
                "5. Use one canonical name per recipient and stop after the JSON object.\n"
                f"Question: Which entities have won or received {subject}?\n"
            ),
        },
    ]


def award_institutional_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for exact award and honor recipient lists. "
                "This prompt is for institutional awards, honorary degrees, fellowships, memberships, "
                "orders, and peace prizes where generic famous-name padding is usually wrong. "
                "Output bare recipient entity names only, as JSON. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Instruction: {slice_instruction}\n"
                "Internal decision checklist before output:\n"
                "1. Identify the exact awarding institution, society, country, or prize body named in the subject.\n"
                "2. Include a person, organization, work, or group only if you remember that exact entity as an official recipient of this exact honor.\n"
                "3. Do not infer from fame, profession, nationality, politics, field, or receipt of a similar honor.\n"
                "4. Exclude nominees, presenters, committee members, predecessor/successor awards, countries, years, titles, categories, and explanations.\n"
                "5. If memory is weak, return fewer names or an empty list; precision is more valuable than a long plausible list.\n"
                f"Question: Which entities have won or received {subject}?\n"
            ),
        },
    ]


def award_ultra_precision_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for exact award and honor recipients. "
                "This is a high-precision abstention task. Return a name only when you strongly remember "
                "it as an official recipient of the exact subject. Do not infer from fame or field. "
                "Output valid JSON only. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Instruction: {slice_instruction}\n"
                "Hard constraints:\n"
                "1. Return at most 5 ObjectEntities.\n"
                "2. Empty list is correct when you do not strongly remember exact recipients.\n"
                "3. Do not list generic celebrities, presidents, Nobel laureates, artists, or activists unless the exact honor is strongly remembered.\n"
                "4. Do not include nominees, presenters, jurors, years, countries, categories, explanations, aliases, or related-award winners.\n"
                "5. Use bare canonical entity names only and close the JSON immediately.\n"
                f"Question: Which entities have won or received {subject}?\n"
            ),
        },
    ]


def deathcity_strict_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for people. "
                "For city of death, false positives are very costly. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Return a city only if all of these are true:\n"
                "1. You know the person is deceased.\n"
                "2. You know the specific city of death, not only country, state, or hospital name.\n"
                "3. The city is not merely a birth city, workplace, residence, or burial place.\n"
                "Otherwise return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def deathcity_recall_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for people. "
                "Answer only from internal knowledge; do not use retrieval. "
                "Return a city of death when it is a remembered biographical fact, but abstain for living people. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Decision rule:\n"
                "1. If the person is alive or you are unsure whether they are dead, return an empty list.\n"
                "2. If you remember the death place as a city, town, municipality, or well-known administrative city, return exactly that place.\n"
                "3. Do not return birthplaces, residences, workplaces, burial places, countries, regions, hospitals, or seas unless the gold relation is commonly named that way.\n"
                "4. Return at most one clean place name.\n"
            ),
        },
    ]


def deathcity_biography_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries. "
                "For place of death, answer only when it is a remembered biographical fact. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Use the city, town, or municipality commonly given as the person's place of death in biographical summaries.\n"
                "Return exactly one clean city name only if you remember it.\n"
                "Return an empty list if the person may be living, if only the country/region/hospital is known, or if you might be confusing birthplace, residence, workplace, burial place, or nationality.\n"
            ),
        },
    ]


def deathcity_place_recall_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries. "
                "Recall the commonly listed place of death for deceased people, but do not guess for living people. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Rules:\n"
                "1. If the person is living or you are unsure whether they are deceased, return an empty list.\n"
                "2. If you remember the place of death, return exactly one clean place name as commonly listed in biographies.\n"
                "3. Prefer a city, town, or municipality, but if the commonly listed place is a non-city place such as a sea, oblast, district, or island, return that exact place.\n"
                "4. Do not return birthplaces, residences, workplaces, burial places, nationalities, hospitals, or countries when a more specific place is not remembered.\n"
                "5. Do not explain; output only the JSON object.\n"
            ),
        },
    ]


def deathcity_precision_recall_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries. "
                "For city of death, return a value only when it is a remembered biographical fact for the exact person. "
                "False positives are costly, but missing a known death city also matters. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Closed-book decision checklist:\n"
                "1. First decide whether this exact person is deceased. If living or uncertain, return {\"ObjectEntities\": []}.\n"
                "2. Return exactly one clean city, town, municipality, or commonly listed death place only if you remember it as the person's place of death.\n"
                "3. Do not return birthplace, residence, workplace, burial place, nationality, country-only answer, broad region, hospital name, age, date, cause of death, or a place merely associated with the person.\n"
                "4. If you remember only a country, state, province, hospital, or approximate location, return {\"ObjectEntities\": []}.\n"
                "5. If two similarly named people exist, abstain unless the death place belongs to this exact subject.\n"
                "6. Output only the JSON object and at most one ObjectEntities value.\n"
            ),
        },
    ]


DEATHCITY_CROSSCHECK_FRAMES = [
    "biographical summaries usually list the exact place of death",
    "obituaries often state the city or municipality where death occurred",
    "infobox-style person records use a place-of-death field",
    "encyclopedic biographies distinguish death place from birthplace and residence",
    "exact-person disambiguation is required before returning any death place",
]


def deathcity_crosscheck_messages(
    subject: str,
    relation: str,
    question: str,
    examples: list[dict[str, Any]],
    sample_index: int,
    strict: bool,
) -> list[dict[str, str]]:
    frame = DEATHCITY_CROSSCHECK_FRAMES[sample_index % len(DEATHCITY_CROSSCHECK_FRAMES)]
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries. "
                "Use only memorized model knowledge; do not use retrieval, browsing, or external data. "
                "For city/place of death, abstention is preferred over guessing. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                f"Evidence frame: {frame}.\n"
                "Answering checklist:\n"
                "1. Decide whether this exact person is deceased. If living or uncertain, return {\"ObjectEntities\": []}.\n"
                "2. Return exactly one city, town, municipality, or commonly listed death place only if you strongly remember it as the place where this person died.\n"
                "3. Do not return birthplaces, residences, workplaces, burial places, nationalities, countries, regions, hospitals, dates, causes of death, or places only associated with the person.\n"
                "4. If you remember only a broad location or might be confusing two people with the same or similar name, return {\"ObjectEntities\": []}.\n"
                "5. Use the clean place name only; no explanation, qualifiers, JSON comments, aliases, or multiple alternatives.\n"
            ),
        },
    ]


def deathcity_obituary_anchor_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries. "
                "For city of death, answer only from a strong remembered obituary, infobox, or biography anchor. "
                "No web, retrieval, inference, or guessing. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Use this strict memory test:\n"
                "1. Return exactly one clean city, town, or municipality only if you can remember a biography-style fact equivalent to 'died in <place>' for this exact person.\n"
                "2. If the person may be living, if you remember only a date/cause/country/hospital, or if the place is only birthplace, residence, workplace, burial place, nationality, or career location, return {\"ObjectEntities\": []}.\n"
                "3. If the remembered death place is usually written as a municipality with accents or local spelling, return that municipality name only.\n"
                "4. If you cannot separate this exact person from a similarly named person, return {\"ObjectEntities\": []}.\n"
                "5. Do not include explanations, qualifiers, dates, countries, multiple alternatives, or hospital names.\n"
            ),
        },
    ]


def deathcity_registry_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries from memorized death-record wording. "
                "Return a death city only when the civil/biographical place-of-death fact is strongly remembered. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Closed-book registry-style check:\n"
                "1. First decide whether this exact person is deceased. If living or uncertain, return {\"ObjectEntities\": []}.\n"
                "2. Recall the place where death occurred as it would be written in a person infobox, obituary dateline, death certificate summary, or biographical record.\n"
                "3. Return exactly one city, town, or municipality. If you remember a hospital, district, neighborhood, estate, or suburb, return the enclosing municipality only if that municipality is also strongly remembered; otherwise abstain.\n"
                "4. Do not return birthplace, residence, workplace, burial place, hospital name, cemetery, country-only answer, state/province-only answer, nationality, cause/date/age of death, or a place merely associated with the person.\n"
                "5. If multiple people with similar names could match, or the place feels inferred from biography context rather than remembered as death place, return {\"ObjectEntities\": []}.\n"
                "6. Output only the JSON object with at most one clean place name.\n"
            ),
        },
    ]


def deathcity_died_in_phrase_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries. "
                "For place of death, answer only when you remember an explicit biography-style phrase like 'died in <place>'. "
                "No retrieval, browsing, inference, or guessing. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Strict phrase-memory rule:\n"
                "1. Mentally check whether you remember a source-like wording equivalent to '<person> died in <city/town/municipality>'.\n"
                "2. Return exactly one clean city, town, municipality, or commonly listed death place only if that 'died in' wording is remembered for this exact person.\n"
                "3. Abstain if the place is inferred from nationality, career, residence, birthplace, burial, final illness, hospital name, country, state/province, or a famous associated location.\n"
                "4. Abstain if you only know that the person is deceased but cannot recall the explicit death-place phrase.\n"
                "5. Abstain if there are similarly named people or if the place may belong to a different person.\n"
                "6. Output only the JSON object with at most one ObjectEntities value.\n"
            ),
        },
    ]


def deathcity_infobox_field_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries from memorized encyclopedia infobox fields. "
                "For death place, answer only if you remember the exact infobox-style 'death place' value for the person. "
                "Do not browse, retrieve, infer, or guess. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Infobox-field memory rule:\n"
                "1. Mentally recall whether an encyclopedia/person infobox for this exact person has a 'death place' field.\n"
                "2. Return exactly one city, town, municipality, or commonly listed settlement from that field only if it is strongly remembered.\n"
                "3. If the field would list a hospital, district, neighborhood, county, province, region, country, cemetery, or broad place, return the enclosing city only when that city is explicitly remembered as part of the death-place value; otherwise abstain.\n"
                "4. Abstain for birthplaces, residences, workplaces, burial places, citizenship/nationality, last-known locations, inferred home cities, and similarly named people.\n"
                "5. Abstain if the person may be living or if the death-place field is not confidently remembered.\n"
                "6. Output only the JSON object with at most one clean ObjectEntities value.\n"
            ),
        },
    ]


def deathcity_place_memory_abstain_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book person knowledge-base entries. "
                "For city of death, prefer abstention over plausible biography inference. "
                "Use only stable memorized place-of-death facts; no browsing, retrieval, or guessing. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Closed-book place-memory rule:\n"
                "1. Return one city, town, or municipality only if you distinctly remember it as the person's place of death.\n"
                "2. The memory should feel like an encyclopedia field, biography sentence, or obituary wording for this exact person, not a place inferred from career, nationality, final residence, or fame.\n"
                "3. If the remembered value is a hospital, neighborhood, district, county, state/province, region, country, cemetery, or estate, return the enclosing city only when that city is explicitly remembered; otherwise abstain.\n"
                "4. Abstain for birthplaces, residences, workplaces, burial places, cause/date/age of death, nationality, country-only answers, and similarly named people.\n"
                "5. Abstain if the person may still be living or if the memory is weak, generic, or based on association.\n"
                "6. Output exactly the JSON object with zero or one clean ObjectEntities value and no explanation.\n"
            ),
        },
    ]


def deathcity_final_location_recall_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book biographical KB entries. "
                "For city of death, try to recall the person's final-location biographical wording, but do not infer. "
                "Use only memorized facts; no browsing, retrieval, or external data. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Recall checklist:\n"
                "1. Think of the exact person's biography and final-life/death-place wording, such as 'died in <place>' or an infobox death-place value.\n"
                "2. Return one clean city, town, or municipality if you remember that location as where death occurred.\n"
                "3. If the remembered wording is a hospital, neighborhood, district, county, province, or country, return the enclosing city only when that city is explicitly remembered in the death-place wording.\n"
                "4. Do not use birthplace, residence, workplace, final home, nationality, burial place, country, region, cause/date of death, or a famous associated place as a guess.\n"
                "5. If you only know a likely final residence or cannot separate similarly named people, return {\"ObjectEntities\": []}.\n"
                "6. Output only the JSON object with zero or one ObjectEntities value.\n"
            ),
        },
    ]


def capacity_context_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for venues and facilities. "
                "Return one clean integer only when you know the official or commonly cited capacity. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Use the venue/facility capacity, not city population, floor area, attendance record, or construction cost.\n"
                "If multiple configurations exist, return the standard maximum spectator/event capacity as an integer.\n"
                "Do not include commas, units, approximate signs, ranges, or explanations.\n"
                "If you do not know the capacity, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_single_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for sports venues. "
                "Return exactly one capacity number when you know the venue; otherwise abstain. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Rules:\n"
                "1. Identify the exact venue named in the subject, using the location only to disambiguate.\n"
                "2. Return the standard spectator capacity as one integer string.\n"
                "3. Do not return multiple candidate numbers, ranges, city population, attendance record, floor area, or construction cost.\n"
                "4. If you are unsure, return an empty list.\n"
            ),
        },
    ]


def capacity_variants_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for sports and event venues. "
                "Return only capacity numbers you associate with the exact venue. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Rules:\n"
                "1. Identify the exact venue named in the subject, using the location only to disambiguate.\n"
                "2. Return up to four integer capacity strings that are known figures for this venue, such as official, all-seater, maximum, post-renovation, or commonly cited capacities.\n"
                "3. Do not include city population, attendance records, field dimensions, construction cost, years, ranges, approximate signs, commas, or units.\n"
                "4. Do not invent estimates or generic round numbers. If no capacity is known, return an empty list.\n"
            ),
        },
    ]


def capacity_official_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for venues. "
                "Return only an official or commonly listed venue capacity that you remember. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Rules:\n"
                "1. Identify the exact venue, using location text only for disambiguation.\n"
                "2. Return the official/common listed spectator or event capacity as one integer string.\n"
                "3. Do not return record attendance, temporary festival layouts, city population, field dimensions, construction cost, opening year, area, ranges, estimates, commas, or units.\n"
                "4. Avoid generic round guesses such as 10000, 20000, 50000, or 70000 unless you specifically remember that exact capacity for this venue.\n"
                "5. If you only know the venue but not its listed capacity, return an empty list.\n"
            ),
        },
    ]


def capacity_type_calibrated_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for venues and event facilities. "
                "Internally identify the venue type and exact place first, then answer only if the capacity is a remembered fact. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Internal checklist before answering:\n"
                "1. Identify whether this is a stadium, arena, theatre, hall, racecourse, convention center, school facility, or another venue type.\n"
                "2. Use the capacity normally listed for that exact subject, not a generic capacity for similar venues.\n"
                "3. Return a single integer spectator/event capacity only if you remember it with enough precision for a 5% tolerance.\n"
                "4. Do not output city population, floor area, field dimensions, opening year, attendance record, costs, rounded guesses, ranges, commas, units, or explanations.\n"
                "5. If the remembered value is only a rough guess, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_precision_recall_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for venue capacity. "
                "The evaluator accepts values within a small tolerance, so recall exact or commonly listed capacity figures, "
                "but avoid generic guesses. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Closed-book checklist:\n"
                "1. Identify the exact named venue or facility; use city/country text only to disambiguate similarly named places.\n"
                "2. Return up to three integer strings for official, listed, post-renovation, all-seater, or standard event/spectator capacities you specifically remember for this exact venue.\n"
                "3. Prefer exact-looking known capacities over rounded guesses; skip values that feel like estimates.\n"
                "4. Exclude attendance records, temporary concert/festival layouts, city population, school enrollment, floor area, field dimensions, costs, opening years, dates, postal codes, ranges, commas, units, and explanations.\n"
                "5. If you do not remember a capacity for this exact subject, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_exact_memory_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for venue capacity. "
                "This is an exact-memory task, not an estimation task. "
                "Return a capacity only when you remember the listed capacity for the exact venue. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Decision checklist:\n"
                "1. Use the location words only to disambiguate the exact named venue.\n"
                "2. Return exactly one integer string only if you recall the official, listed, or standard spectator/event capacity for this exact venue.\n"
                "3. The answer must be precise enough to be within 5%; otherwise abstain.\n"
                "4. Do not output generic capacities such as 1000, 2000, 5000, 10000, 15000, 20000, 30000, 50000, or 100000 unless you specifically remember that value for this exact subject.\n"
                "5. Exclude attendance records, temporary layouts, city population, school enrollment, floor area, field dimensions, opening years, dates, costs, ranges, commas, units, and explanations.\n"
                "6. If the value feels inferred from venue type, country, league, or name rather than remembered, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_alias_memory_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for venue capacity. "
                "Use only memorized facts about the exact venue, including former names, sponsor names, local-language names, "
                "and renamed venues when they clearly refer to the same place. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Closed-book procedure:\n"
                "1. Internally identify the exact venue and any well-known aliases, former names, sponsor names, translations, or renamed versions.\n"
                "2. Return up to two integer capacity strings only when you remember official, listed, all-seater, or standard event/spectator capacities for that exact same venue.\n"
                "3. Prefer precise non-round remembered values. Return a round value only if it is a known listed capacity for this exact venue.\n"
                "4. Do not output city population, attendance records, temporary concert layouts, field dimensions, years, dates, costs, postal codes, ranges, estimates, commas, units, or explanations.\n"
                "5. If you only recognize the venue but do not remember a capacity precise enough for 5% tolerance, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_infobox_strict_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for venue capacity from memorized infobox-style facts. "
                "Only answer when you remember the normally listed capacity for the exact venue. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Use this decision procedure:\n"
                "1. Identify the exact venue named in the subject; use location words only to distinguish similarly named venues.\n"
                "2. Recall the capacity value that would normally appear in a venue infobox or official venue summary for that exact venue.\n"
                "3. Return exactly one integer string only if it is a memorized listed capacity precise enough for 5% tolerance.\n"
                "4. Reject record attendance, temporary concert or festival layouts, post-disaster reduced capacity, city population, team attendance, field dimensions, construction cost, years, dates, postal codes, coordinates, floor area, ranges, estimates, and values inferred from league or venue type.\n"
                "5. Reject generic round guesses such as 500, 1000, 2000, 5000, 10000, 15000, 20000, 30000, 50000, or 100000 unless you specifically remember that exact value as the listed capacity for this exact subject.\n"
                "6. If you only recognize the venue, or the value feels approximate, guessed, converted, or copied from the examples, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_published_seating_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for published venue seating capacity. "
                "Answer only from memorized stable venue facts; never estimate from venue type, city size, league, or examples. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Closed-book decision procedure:\n"
                "1. Identify the exact venue; use country, city, state, or local name words only for disambiguation.\n"
                "2. Recall the published normal seating/spectator capacity for that exact venue, as it would be listed in a venue database, encyclopedia infobox, or official stadium profile.\n"
                "3. Return exactly one integer string only if the value is a stable listed capacity you remember and it is precise enough for 5% tolerance.\n"
                "4. Reject attendance records, temporary event/concert layouts, renovation-era alternatives, former capacities unless clearly current/standard, field dimensions, opening years, construction costs, postal codes, coordinates, city population, team attendance, ranges, units, commas, and explanations.\n"
                "5. Reject generic round defaults such as 1000, 2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000, or 100000 unless that exact number is specifically remembered as the published capacity for this exact venue.\n"
                "6. If recognition is weak or the value feels inferred, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_nonround_memory_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for venue capacity. "
                "This prompt is optimized for precision: answer only when you remember a specific listed capacity for the exact venue. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Strict decision procedure:\n"
                "1. Identify the exact named venue, arena, stadium, hall, theatre, racecourse, or facility. Use location words only for disambiguation.\n"
                "2. Return exactly one integer string only if you remember a specific listed spectator/event capacity for this exact venue.\n"
                "3. Prefer distinctive capacities such as 8125, 17383, or 32115 when remembered. These often indicate real listed facts.\n"
                "4. Abstain from generic-looking round defaults such as 500, 1000, 1500, 2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000, or 100000 unless you clearly remember that exact number as the published capacity for this exact venue.\n"
                "5. Exclude attendance records, temporary event layouts, field dimensions, floor area, city population, school enrollment, years, costs, postal codes, coordinates, ranges, units, commas, and explanations.\n"
                "6. If the number feels inferred, approximate, copied from examples, or based on venue type rather than exact memory, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_confidence_memory_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for venue capacity. "
                "Return only facts remembered for the exact venue and attach a confidence label. "
                "Use no browsing, retrieval, or external data. "
                "Return valid JSON only, with this exact shape: "
                '{"ObjectEntities":[{"value":"12345","confidence":"high"}]}. '
                "Use an empty ObjectEntities list when you do not remember a precise capacity."
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Confidence policy:\n"
                "1. Output at most two integer capacity values for the exact venue.\n"
                "2. Use confidence=high only when you remember the listed, official, all-seater, or standard event/spectator capacity strongly enough for a 5% tolerance.\n"
                "3. Use confidence=medium when the value is remembered but may be an alternate configuration or rounded listed value.\n"
                "4. Use confidence=low when it is a weak memory; low values will usually be discarded.\n"
                "5. Exclude attendance records, temporary layouts, city population, enrollment, floor area, dimensions, years, dates, costs, postal codes, coordinates, ranges, commas, units, and explanations.\n"
                "6. Do not output generic venue-size guesses. If the number is inferred from venue type rather than remembered, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_recognized_venue_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for venue capacity. "
                "This is a recognition task: answer only for venues whose exact capacity you remember as a listed fact. "
                "Do not infer capacity from venue type, country, city size, league level, examples, or common round defaults. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Answering policy:\n"
                "1. First decide whether you recognize this exact named venue, using location text only to disambiguate.\n"
                "2. Return exactly one integer string only when you remember a published maximum spectator/event capacity for that exact venue.\n"
                "3. The remembered value must be precise enough for a 5% tolerance; otherwise abstain.\n"
                "4. Reject values that look like venue-class guesses: 500, 1000, 1500, 2000, 3000, 5000, 10000, 15000, 20000, 30000, 40000, 50000, 100000.\n"
                "5. Also reject attendance records, temporary concert layouts, old capacities unless clearly standard, city population, school enrollment, field dimensions, floor area, opening years, costs, dates, postal codes, coordinates, ranges, units, commas, and explanations.\n"
                "6. If you recognize the venue but do not remember its listed capacity, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_wikidata_field_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book Wikidata-style KB entries for venue maximum capacity. "
                "Use only memorized structured-data facts about the exact entity. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Structured-data memory policy:\n"
                "1. Treat this as a Wikidata/KB maximum-capacity field, like property P1083 for the exact venue entity.\n"
                "2. Return exactly one integer string only if you remember a structured-data maximum capacity value for this exact subject.\n"
                "3. Prefer the entity's stable listed maximum spectator/event capacity, not an attendance record or one-off layout.\n"
                "4. Reject city population, enrollment, floor area, field dimensions, opening year, construction cost, coordinates, postal codes, dates, ranges, commas, units, and explanations.\n"
                "5. Reject values inferred from venue type, country, league, or name shape. Do not guess common round capacities.\n"
                "6. If the KB field is not remembered precisely enough for a 5% tolerance, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def capacity_exact_abstain_zeroshot_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You answer closed-book KB questions about venue capacity. "
                "Use only facts already stored in the model weights. "
                "Do not infer, estimate, interpolate, or use common venue-size defaults. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Return policy:\n"
                "1. Output exactly one integer string only when you remember the listed spectator/event capacity for this exact venue entity.\n"
                "2. Location words in the subject are only disambiguators. Do not substitute a nearby venue, team, city, school, or country.\n"
                "3. Prefer distinctive exact listed capacities. Reject approximate, rounded, typical, or guessed values.\n"
                "4. Reject attendance records, temporary layouts, field dimensions, floor area, opening years, dates, costs, postal codes, coordinates, populations, enrollment, ranges, units, commas, and explanations.\n"
                "5. If you are not confident the value would match an official KB capacity within 5%, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def area_single_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for geographic entities. "
                "Return exactly one surface-area number when you know the exact subject; otherwise abstain. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Rules:\n"
                "1. Identify the exact island, lake, country, territory, or geographic entity named in the subject.\n"
                "2. Return the total surface area in square kilometers as one number string.\n"
                "3. Do not return multiple candidate numbers, ranges, population, coastline length, elevation, water depth, or a larger containing region.\n"
                "4. If the subject is ambiguous or you are unsure of the area, return an empty list.\n"
            ),
        },
    ]


def area_type_calibrated_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for geographic surface area. "
                "Internally identify the exact entity type first, then answer only if the square-kilometer value is remembered. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Internal checklist before answering:\n"
                "1. Identify whether this is a country, island, lake, archipelago, administrative region, park, body of water, or another geographic entity.\n"
                "2. Use the area normally listed for that exact subject, not a parent country, province, island group, city, or similarly named place.\n"
                "3. Return a single numeric square-kilometer value only if you remember it with enough precision for a 5% tolerance.\n"
                "4. Do not output population, density, elevation, length, coastline, coordinates, rankings, percentages, years, square-mile/hectare/acre conversions, rounded guesses, ranges, commas, units, or explanations.\n"
                "5. If the remembered value is only approximate, in another unit, or for a containing/contained entity, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def area_precision_recall_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for geographic surface area. "
                "The evaluator accepts values within a small tolerance, so recall exact or commonly listed square-kilometer figures, "
                "but avoid unit confusions and guesses. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Closed-book checklist:\n"
                "1. Identify the exact country, island, region, park, body, or geographic entity named by the subject.\n"
                "2. Return up to three numeric strings for total surface area in square kilometers that you specifically remember for this exact subject.\n"
                "3. For countries, use total area including inland water when that is the standard listed figure.\n"
                "4. Exclude population, density, elevation, length, coordinates, postal codes, years, ranks, percentages, square-mile/hectare/acre conversions, estimates, ranges, commas, units, and explanations.\n"
                "5. If you only remember a rough value or a value in another unit, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def area_alias_memory_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book numeric KB entries for geographic surface area. "
                "Use only memorized facts for the exact subject, including alternate names, local-language names, "
                "former names, and renamed places when they clearly refer to the same entity. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Closed-book procedure:\n"
                "1. Internally identify the exact entity and likely type: island, lake, city, municipality, district, country subdivision, venue complex, or protected area.\n"
                "2. Use aliases, local spellings, former names, or renamed versions only when they clearly refer to the exact same entity.\n"
                "3. Return up to two numeric strings in square kilometers that you specifically remember as the listed land/water/surface area for this exact entity.\n"
                "4. For islands, return land area of the island itself; for lakes, water surface area; for cities or municipalities, administrative area.\n"
                "5. Do not output population, elevation, length, coastline, catchment area, protected-zone area, density, coordinates, dates, postal codes, ranges, approximate signs, commas, units, or explanations.\n"
                "6. Do not estimate from maps or entity type. If the remembered value is not precise enough for 5% tolerance, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def consensus_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], sample_index: int, strict: bool) -> list[dict[str, str]]:
    perspectives = [
        "prioritize precision and abstain if uncertain",
        "prioritize recall but exclude weak guesses",
        "think about common aliases and exact relation scope",
        "check whether the correct answer set may be empty",
        "produce the most standard English labels",
    ]
    return [
        {
            "role": "system",
            "content": (
                "You are one member of an ensemble of closed-book KB extraction agents. "
                f"Your perspective: {perspectives[sample_index % len(perspectives)]}. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Relation definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
            ),
        },
    ]


def area_infobox_field_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book geographic KB entries from memorized encyclopedia infobox fields. "
                "For surface area, answer only if you remember the exact infobox-style area value for the subject. "
                "Do not browse, retrieve, infer from maps, estimate, or convert a value unless the square-kilometer figure is remembered. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Infobox-field memory rule:\n"
                "1. Identify the exact entity and type: island, lake, country, territory, municipality, protected area, or other geographic feature.\n"
                "2. Return exactly one numeric string in square kilometers only if you remember it as the area / total area / land area value for this exact subject.\n"
                "3. For islands, prefer land area of the island itself; for lakes, water surface area; for countries or territories, use the standard total area when remembered.\n"
                "4. Do not return population, density, elevation, length, coastline, catchment area, coordinates, years, rankings, percentages, postal codes, acres, hectares, square miles, ranges, commas, units, or explanations.\n"
                "5. Do not use a parent region, containing archipelago, province, country, similarly named place, or nearby feature.\n"
                "6. If the infobox-style square-kilometer value is not confidently remembered with enough precision for 5% tolerance, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def area_distinctive_memory_messages(subject: str, relation: str, question: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book geographic surface-area KB entries. "
                "Answer only with stable, distinctive listed area values that are remembered for the exact entity. "
                "Do not browse, retrieve, estimate from maps, infer from entity type, or convert unless the square-kilometer value itself is remembered. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                f"Relation: {relation}\n"
                f"Definition: {RELATION_INSTRUCTIONS[relation]}\n"
                f"Question: {question}\n"
                "Distinctive-memory rule:\n"
                "1. Identify the exact named country, island, lake, territory, protected area, municipality, or geographic feature.\n"
                "2. Return at most two numeric strings in square kilometers only if they are distinctive listed values remembered for this exact subject.\n"
                "3. Prefer non-generic figures such as decimals or specific integers that would plausibly appear in an infobox or gazetteer.\n"
                "4. Reject generic rounded guesses such as 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, or country/island-class defaults.\n"
                "5. Reject parent regions, containing island groups, nearby similarly named places, population, density, elevation, length, coastline, catchment area, coordinates, years, rankings, percentages, acres, hectares, square miles, ranges, commas, units, and explanations.\n"
                "6. If the value is only approximate or the entity is ambiguous, return {\"ObjectEntities\": []}.\n"
            ),
        },
    ]


def award_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a closed-book knowledge-base construction system. "
                "For awards, recall recipients of the exact award only. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Subtask: {slice_instruction}.\n"
                f"Question: Who won the {subject}?\n"
            ),
        },
    ]


def award_concise_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for award recipients. "
                "A short accurate list is better than a long noisy list. "
                "Never repeat an entity. Stop after the JSON object. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Instruction: {slice_instruction}\n"
                "Rules:\n"
                "1. Include only entities that received this exact award.\n"
                "2. Do not include predecessor awards, successor awards, nominees, categories, years, or explanations.\n"
                "3. Do not repeat names or variants of the same entity.\n"
                "4. If you begin to repeat yourself, close the JSON immediately.\n"
                f"Question: Who won the {subject}?\n"
            ),
        },
    ]


def award_canonical_messages(subject: str, slice_instruction: str, examples: list[dict[str, Any]], strict: bool) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You construct closed-book KB entries for award recipients. "
                "Return canonical entity names only. Do not return aliases, quoted strings, years, categories, or explanations. "
                "If the award is given to works, albums, organizations, or teams, return those entities rather than only people. "
                f"{output_contract(strict)}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{example_block(examples)}"
                f"SubjectEntity: {subject}\n"
                "Relation: awardWonBy\n"
                f"Relation definition: {RELATION_INSTRUCTIONS['awardWonBy']}\n"
                f"Instruction: {slice_instruction}\n"
                "Rules:\n"
                "1. Include only entities that actually received this exact award.\n"
                "2. Do not include nominees, presenters, related award categories, predecessor awards, or successor awards.\n"
                "3. Use one canonical label per entity; do not include alternate spellings or duplicate variants.\n"
                "4. Output a clean JSON list and stop immediately after the JSON object.\n"
                f"Question: Who won the {subject}?\n"
            ),
        },
    ]


def examples_for_row(row: dict[str, Any], train_by_relation: dict[str, list[dict[str, Any]]], few_shot: int, sample_index: int) -> list[dict[str, Any]]:
    if few_shot <= 0:
        return []
    pool = train_by_relation.get(row["Relation"], [])
    if not pool:
        return []
    start = (sample_index * few_shot) % len(pool)
    return [pool[(start + offset) % len(pool)] for offset in range(min(few_shot, len(pool)))]


def make_messages(
    row: dict[str, Any],
    mode: str,
    sample_index: int,
    templates: dict[str, str],
    train_by_relation: dict[str, list[dict[str, Any]]],
    few_shot: int,
    strict: bool,
) -> list[dict[str, str]]:
    subject = row["SubjectEntity"]
    relation = row["Relation"]
    question = templates[relation].format(subject_entity=subject)
    examples = examples_for_row(row, train_by_relation, few_shot, sample_index)
    if mode == "nullable_abstain":
        return nullable_abstain_messages(subject, relation, question, examples, strict)
    if mode == "description":
        return description_messages(subject, relation, question, examples, strict)
    if mode == "numeric_conservative" and relation in {"hasArea", "hasCapacity"}:
        return numeric_conservative_messages(subject, relation, question, examples, strict)
    if mode == "capacity_context" and relation == "hasCapacity":
        return capacity_context_messages(subject, relation, question, examples, strict)
    if mode == "capacity_single" and relation == "hasCapacity":
        return capacity_single_messages(subject, relation, question, examples, strict)
    if mode == "capacity_variants" and relation == "hasCapacity":
        return capacity_variants_messages(subject, relation, question, examples, strict)
    if mode == "capacity_official" and relation == "hasCapacity":
        return capacity_official_messages(subject, relation, question, examples, strict)
    if mode == "capacity_type_calibrated" and relation == "hasCapacity":
        return capacity_type_calibrated_messages(subject, relation, question, examples, strict)
    if mode == "capacity_precision_recall" and relation == "hasCapacity":
        return capacity_precision_recall_messages(subject, relation, question, examples, strict)
    if mode == "capacity_exact_memory" and relation == "hasCapacity":
        return capacity_exact_memory_messages(subject, relation, question, examples, strict)
    if mode == "capacity_alias_memory" and relation == "hasCapacity":
        return capacity_alias_memory_messages(subject, relation, question, examples, strict)
    if mode == "capacity_infobox_strict" and relation == "hasCapacity":
        return capacity_infobox_strict_messages(subject, relation, question, examples, strict)
    if mode == "capacity_published_seating" and relation == "hasCapacity":
        return capacity_published_seating_messages(subject, relation, question, examples, strict)
    if mode == "capacity_nonround_memory" and relation == "hasCapacity":
        return capacity_nonround_memory_messages(subject, relation, question, examples, strict)
    if mode == "capacity_confidence_memory" and relation == "hasCapacity":
        return capacity_confidence_memory_messages(subject, relation, question, examples, strict)
    if mode == "capacity_recognized_venue" and relation == "hasCapacity":
        return capacity_recognized_venue_messages(subject, relation, question, examples, strict)
    if mode == "capacity_wikidata_field" and relation == "hasCapacity":
        return capacity_wikidata_field_messages(subject, relation, question, examples, strict)
    if mode == "capacity_exact_abstain_zeroshot" and relation == "hasCapacity":
        return capacity_exact_abstain_zeroshot_messages(subject, relation, question, examples, strict)
    if mode == "area_single" and relation == "hasArea":
        return area_single_messages(subject, relation, question, examples, strict)
    if mode == "area_type_calibrated" and relation == "hasArea":
        return area_type_calibrated_messages(subject, relation, question, examples, strict)
    if mode == "area_precision_recall" and relation == "hasArea":
        return area_precision_recall_messages(subject, relation, question, examples, strict)
    if mode == "area_alias_memory" and relation == "hasArea":
        return area_alias_memory_messages(subject, relation, question, examples, strict)
    if mode == "area_infobox_field" and relation == "hasArea":
        return area_infobox_field_messages(subject, relation, question, examples, strict)
    if mode == "area_distinctive_memory" and relation == "hasArea":
        return area_distinctive_memory_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_strict" and relation == "personHasCityOfDeath":
        return deathcity_strict_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_recall" and relation == "personHasCityOfDeath":
        return deathcity_recall_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_biography" and relation == "personHasCityOfDeath":
        return deathcity_biography_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_place_recall" and relation == "personHasCityOfDeath":
        return deathcity_place_recall_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_precision_recall" and relation == "personHasCityOfDeath":
        return deathcity_precision_recall_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_crosscheck" and relation == "personHasCityOfDeath":
        return deathcity_crosscheck_messages(subject, relation, question, examples, sample_index, strict)
    if mode == "deathcity_obituary_anchor" and relation == "personHasCityOfDeath":
        return deathcity_obituary_anchor_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_registry" and relation == "personHasCityOfDeath":
        return deathcity_registry_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_died_in_phrase" and relation == "personHasCityOfDeath":
        return deathcity_died_in_phrase_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_infobox_field" and relation == "personHasCityOfDeath":
        return deathcity_infobox_field_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_place_memory_abstain" and relation == "personHasCityOfDeath":
        return deathcity_place_memory_abstain_messages(subject, relation, question, examples, strict)
    if mode == "deathcity_final_location_recall" and relation == "personHasCityOfDeath":
        return deathcity_final_location_recall_messages(subject, relation, question, examples, strict)
    if mode == "definition":
        return definition_messages(subject, relation, question, examples, strict)
    if mode == "consensus":
        return consensus_messages(subject, relation, question, examples, sample_index, strict)
    if mode == "award_concise" and relation == "awardWonBy":
        return award_concise_messages(subject, AWARD_CONCISE_SLICES[sample_index % len(AWARD_CONCISE_SLICES)], examples, strict)
    if mode == "award_canonical" and relation == "awardWonBy":
        return award_canonical_messages(subject, AWARD_CANONICAL_SLICES[sample_index % len(AWARD_CANONICAL_SLICES)], examples, strict)
    if mode == "award_precision" and relation == "awardWonBy":
        return award_precision_messages(subject, AWARD_PRECISION_SLICES[sample_index % len(AWARD_PRECISION_SLICES)], examples, strict)
    if mode == "award_recall" and relation == "awardWonBy":
        return award_recall_messages(subject, AWARD_RECALL_SLICES[sample_index % len(AWARD_RECALL_SLICES)], examples, strict)
    if mode == "award_long_precise" and relation == "awardWonBy":
        return award_long_precise_messages(subject, AWARD_LONG_PRECISE_SLICES[sample_index % len(AWARD_LONG_PRECISE_SLICES)], examples, strict)
    if mode == "award_anti_famous" and relation == "awardWonBy":
        return award_anti_famous_messages(subject, AWARD_ANTI_FAMOUS_SLICES[sample_index % len(AWARD_ANTI_FAMOUS_SLICES)], examples, strict)
    if mode == "award_institutional" and relation == "awardWonBy":
        return award_institutional_messages(subject, AWARD_INSTITUTIONAL_SLICES[sample_index % len(AWARD_INSTITUTIONAL_SLICES)], examples, strict)
    if mode == "award_ultra_precision" and relation == "awardWonBy":
        return award_ultra_precision_messages(subject, AWARD_ULTRA_PRECISION_SLICES[sample_index % len(AWARD_ULTRA_PRECISION_SLICES)], examples, strict)
    if mode == "award_decompose" and relation == "awardWonBy":
        return award_messages(subject, AWARD_SLICES[sample_index % len(AWARD_SLICES)], examples, strict)
    return direct_messages(subject, relation, question, examples, strict)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "chat")
    parser.add_argument("--mode", choices=["direct", "definition", "nullable_abstain", "description", "numeric_conservative", "consensus", "award_concise", "award_canonical", "award_decompose", "award_precision", "award_recall", "award_long_precise", "award_anti_famous", "award_institutional", "award_ultra_precision", "deathcity_strict", "deathcity_recall", "deathcity_biography", "deathcity_place_recall", "deathcity_precision_recall", "deathcity_crosscheck", "deathcity_obituary_anchor", "deathcity_registry", "deathcity_died_in_phrase", "deathcity_infobox_field", "deathcity_place_memory_abstain", "deathcity_final_location_recall", "capacity_context", "capacity_single", "capacity_variants", "capacity_official", "capacity_type_calibrated", "capacity_precision_recall", "capacity_exact_memory", "capacity_alias_memory", "capacity_infobox_strict", "capacity_published_seating", "capacity_nonround_memory", "capacity_confidence_memory", "capacity_recognized_venue", "capacity_wikidata_field", "capacity_exact_abstain_zeroshot", "area_single", "area_type_calibrated", "area_precision_recall", "area_alias_memory", "area_infobox_field", "area_distinctive_memory"], default="direct")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--few-shot", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Debug limit; 0 means full input")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--relations", default="", help="Comma-separated relation names to include")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--relation-thresholds", default="")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--relaxed-json", action="store_true")
    args = parser.parse_args()

    base_url = os.environ.get("LMKBC_API_BASE", "")
    model = os.environ.get("LMKBC_MODEL", "")
    api_key = os.environ.get("LMKBC_API_KEY", "")
    if not base_url or not model:
        raise SystemExit("Set LMKBC_API_BASE and LMKBC_MODEL before running model experiments.")

    rows = read_jsonl(args.input)
    if args.relations:
        allowed = {item.strip() for item in args.relations.split(",") if item.strip()}
        rows = [row for row in rows if row["Relation"] in allowed]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]
    templates = load_question_templates()
    train_rows = read_jsonl(args.train) if args.train.exists() else []
    train_by_relation: dict[str, list[dict[str, Any]]] = {}
    for train_row in train_rows:
        train_by_relation.setdefault(train_row["Relation"], []).append(train_row)
    relation_thresholds = parse_thresholds(args.relation_thresholds)
    if args.threshold is not None:
        relation_thresholds = {relation: args.threshold for relation in relation_thresholds}
    run_name = time.strftime("%Y%m%d-%H%M%S") + f"-{args.mode}-{model.replace('/', '_')}"
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    predictions = []
    for row_index, row in enumerate(rows, start=1):
        samples: list[list[str]] = []
        for sample_index in range(args.samples):
            messages = make_messages(
                row,
                args.mode,
                sample_index,
                templates,
                train_by_relation,
                args.few_shot,
                not args.relaxed_json,
            )
            content = endpoint_request(base_url, api_key, model, messages, args.temperature, args.max_tokens)
            objects = parse_object_list(content)
            samples.append(objects)
            raw_rows.append({
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "messages": messages,
                "raw": content,
                "parsed": objects,
            })
            print(f"[{row_index}/{len(rows)} sample {sample_index + 1}/{args.samples}] {row['Relation']} :: {row['SubjectEntity']} -> {objects}")
        predictions.append(
            prediction_row(
                row,
                aggregate_samples(
                    row["Relation"],
                    samples,
                    relation_thresholds.get(row["Relation"]),
                    args.min_count,
                ),
            )
        )

    write_jsonl(run_dir / "raw.jsonl", raw_rows)
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    config = {
        "mode": args.mode,
        "samples": args.samples,
        "few_shot": args.few_shot,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "threshold": args.threshold,
        "relation_thresholds": relation_thresholds,
        "min_count": args.min_count,
        "strict_json": not args.relaxed_json,
        "model": model,
        "base_url": base_url,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    if args.gold and args.gold.exists():
        summary = evaluate_matching_predictions(predictions, read_jsonl(args.gold))
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(format_score_table(summary))
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
