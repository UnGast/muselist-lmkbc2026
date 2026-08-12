#!/usr/bin/env python3
"""Deterministic, target-label-blind selection of released-train demonstrations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from lmkbc_utils import canonical_objects


TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
TYPE_TERMS = {
    "academy", "airport", "arena", "award", "bay", "building", "city", "college",
    "company", "county", "dam", "festival", "hall", "hospital", "island", "lake",
    "municipality", "park", "prize", "school", "stadium", "state", "theatre",
    "theater", "town", "university", "venue",
}


@dataclass(frozen=True)
class RankedDemo:
    row: dict[str, Any]
    source_index: int
    relevance: float


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["SubjectEntity"]), str(row["Relation"])


def tokens(text: str) -> set[str]:
    return {token.casefold() for token in TOKEN_RE.findall(text)}


def char_ngrams(text: str, width: int = 3) -> set[str]:
    normalized = " ".join(TOKEN_RE.findall(text.casefold()))
    if len(normalized) <= width:
        return {normalized} if normalized else set()
    return {normalized[index : index + width] for index in range(len(normalized) - width + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def subject_features(subject: str) -> tuple[set[str], set[str], set[str]]:
    subject_tokens = tokens(subject)
    type_tokens = subject_tokens & TYPE_TERMS
    location_tokens: set[str] = set()
    parts = re.split(r"\s+(?:in|at|of)\s+", subject.casefold(), maxsplit=1)
    if len(parts) == 2:
        location_tokens = tokens(parts[1])
    return subject_tokens, type_tokens, location_tokens


def relevance_score(target: str, candidate: str) -> float:
    target_tokens, target_types, target_locations = subject_features(target)
    candidate_tokens, candidate_types, candidate_locations = subject_features(candidate)
    token_score = jaccard(target_tokens, candidate_tokens)
    type_score = jaccard(target_types, candidate_types)
    location_score = jaccard(target_locations, candidate_locations)
    gram_score = jaccard(char_ngrams(target), char_ngrams(candidate))
    return 0.35 * token_score + 0.25 * type_score + 0.25 * location_score + 0.15 * gram_score


def output_signature(row: dict[str, Any]) -> tuple[str, int]:
    """Coarse signature used only to diversify already labeled demonstrations."""
    objects = canonical_objects(row)
    relation = str(row["Relation"])
    if relation in {"hasArea", "hasCapacity"} and objects:
        try:
            value = abs(float(str(objects[0]).replace(",", "")))
        except ValueError:
            return "numeric-unparsed", len(objects)
        magnitude = int(math.floor(math.log10(max(value, 1e-12))))
        return f"numeric-10e{magnitude}", len(objects)
    return "set", len(objects)


def rank_candidates(target: dict[str, Any], pool: list[dict[str, Any]]) -> list[RankedDemo]:
    target_key = row_key(target)
    candidates = [
        RankedDemo(row=row, source_index=index, relevance=relevance_score(str(target["SubjectEntity"]), str(row["SubjectEntity"])))
        for index, row in enumerate(pool)
        if row_key(row) != target_key
    ]
    return sorted(candidates, key=lambda item: (-item.relevance, item.source_index))


def select_demonstrations(
    target: dict[str, Any],
    pool: list[dict[str, Any]],
    count: int,
    strategy: str,
) -> list[RankedDemo]:
    if count <= 0:
        return []
    ranked = rank_candidates(target, pool)
    if strategy == "source":
        return sorted(ranked, key=lambda item: item.source_index)[:count]
    if strategy == "relevant":
        return ranked[:count]
    if strategy != "relevant_diverse":
        raise ValueError(f"Unknown demonstration strategy: {strategy}")

    selected: list[RankedDemo] = []
    seen_signatures: set[tuple[str, int]] = set()
    for item in ranked:
        signature = output_signature(item.row)
        if signature not in seen_signatures:
            selected.append(item)
            seen_signatures.add(signature)
            if len(selected) == count:
                return selected
    selected_indices = {item.source_index for item in selected}
    selected.extend(item for item in ranked if item.source_index not in selected_indices)
    return selected[:count]

