#!/usr/bin/env python3
"""Remove explanation-like artifacts from award recipient predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, format_score_table, normalize_string, read_jsonl, write_jsonl


ARTIFACT_PATTERNS = [
    re.compile(r"^[-*]\s+.*\([^)]*(?:asia|europe|north america|canada|france|israel|uk|united states|us)[^)]*\)", re.I),
    re.compile(r"\b(let'?s|looking closer|geography|winners are|specific names|north america|europe|asia)\b", re.I),
    re.compile(r"^[-*]\s*many winners", re.I),
    re.compile(r"^[-*]\s*$", re.I),
]

LEADING_ARTICLE_ORG_PATTERN = re.compile(
    r"^the\s+(community|international|united|european|african|mothers|women|syrian|white helmets|elders)\b",
    re.I,
)

UNICODE_ARTIFACT_PATTERN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")
CYRILLIC_OR_GREEK_PATTERN = re.compile(r"[\u0370-\u03ff\u0400-\u04ff]")
MODEL_ARTIFACT_PATTERNS = [
    re.compile(r"\bself[- ]correction\b", re.I),
    re.compile(r"\bmust provide only\b", re.I),
    re.compile(r"\bdescription\b", re.I),
    re.compile(r"\bobjectentities\b", re.I),
    re.compile(r"^\s*\}?\]?\s*\}?\s*$", re.I),
    re.compile(r"^\s*(?:\*+\s*)?\(?\s*(?:wait|actually)\b", re.I),
    re.compile(r"\bvacuums?\b", re.I),
]
LOWERCASE_NAME_FRAGMENT_PATTERN = re.compile(r"^[a-z]")
PARENTHETICAL_SUFFIX_PATTERN = re.compile(r"^(.+?)\s+\(([^)]{2,40})\)$")
REPEATED_FRAGMENT_TOKEN_PATTERN = re.compile(r"\w+|[A-Z]\.")


def has_unbalanced_json_brackets(value: str) -> bool:
    text = value.strip()
    return text.count("[") != text.count("]") or text.count("{") != text.count("}")


def is_short_unmatched_quote_fragment(value: str) -> bool:
    text = value.strip()
    return len(text) <= 8 and text.count('"') % 2 == 1


def is_artifact(value: str) -> bool:
    text = value.strip()
    if any(pattern.search(text) for pattern in ARTIFACT_PATTERNS):
        return True
    if len(text) > 90 and ("." in text or ":" in text):
        return True
    return text.count("(") != text.count(")")


def is_model_artifact(value: str) -> bool:
    text = value.strip()
    if UNICODE_ARTIFACT_PATTERN.search(text):
        return True
    if has_unbalanced_json_brackets(text):
        return True
    if is_short_unmatched_quote_fragment(text):
        return True
    return any(pattern.search(text) for pattern in MODEL_ARTIFACT_PATTERNS)


def is_mixed_script_artifact(value: str) -> bool:
    text = value.strip()
    return bool(LATIN_PATTERN.search(text) and CYRILLIC_OR_GREEK_PATTERN.search(text))


def is_lowercase_name_fragment(value: str) -> bool:
    return bool(LOWERCASE_NAME_FRAGMENT_PATTERN.search(value.strip()))


def clean_value(value: str, strip_org_articles: bool) -> str:
    if strip_org_articles and LEADING_ARTICLE_ORG_PATTERN.search(value.strip()):
        return re.sub(r"^the\s+", "", value.strip(), flags=re.I)
    return value


def clean_leading_the(value: str) -> str:
    return re.sub(r"^the\s+", "", value.strip(), flags=re.I)


def is_leading_the_duplicate(value: str, row_values: list[str]) -> bool:
    text = value.strip()
    if not re.match(r"^the\s+", text, flags=re.I):
        return False
    stripped = clean_leading_the(text).casefold()
    return any(other.strip().casefold() == stripped for other in row_values if other.strip() != text)


def is_parenthetical_duplicate_fragment(value: str, row_values: list[str]) -> bool:
    """Drop artifacts like `Bengio (Canada)` when `Yoshua Bengio` is also present."""
    match = PARENTHETICAL_SUFFIX_PATTERN.match(value.strip())
    if not match:
        return False
    base = match.group(1).strip().casefold()
    if len(base) < 4:
        return False
    for other in row_values:
        other_text = other.strip().casefold()
        if other_text == value.strip().casefold():
            continue
        if other_text == base or other_text.endswith(f" {base}"):
            return True
    return False


def is_subject_echo(value: str, subject: str) -> bool:
    return normalize_string(value) == normalize_string(subject)


def is_repeated_fragment_artifact(value: str) -> bool:
    """Detect degenerate strings such as `H. D. H. D. ...` in generated names."""
    text = value.strip()
    if len(text) < 80:
        return False
    tokens = [token.casefold() for token in REPEATED_FRAGMENT_TOKEN_PATTERN.findall(text)]
    if len(tokens) < 20:
        return False
    for size in (1, 2, 3):
        counts: dict[tuple[str, ...], int] = {}
        for index in range(0, len(tokens) - size + 1):
            key = tuple(tokens[index : index + size])
            counts[key] = counts.get(key, 0) + 1
        if counts and max(counts.values()) >= 8:
            return True
    return False


def expand_json_object_entities(value: str) -> list[str] | None:
    text = value.strip()
    if text.endswith("."):
        text = text[:-1].strip()
    if not text.startswith("{"):
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    objects = payload.get("ObjectEntities")
    if not isinstance(objects, list):
        return None
    expanded = [str(obj).strip() for obj in objects if str(obj).strip()]
    return expanded or None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strip-org-articles", action="store_true")
    parser.add_argument("--drop-model-artifacts", action="store_true")
    parser.add_argument("--drop-mixed-script-artifacts", action="store_true")
    parser.add_argument("--drop-lowercase-name-fragments", action="store_true")
    parser.add_argument("--strip-leading-the", action="store_true")
    parser.add_argument("--drop-leading-the-duplicates", action="store_true")
    parser.add_argument("--drop-parenthetical-duplicate-fragments", action="store_true")
    parser.add_argument("--drop-subject-echoes", action="store_true")
    parser.add_argument("--drop-repeated-fragment-artifacts", action="store_true")
    parser.add_argument("--expand-json-object-entities", action="store_true")
    args = parser.parse_args()

    rows = deepcopy(read_jsonl(args.input))
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row["Relation"] != "awardWonBy":
            continue
        old_objects = canonical_objects(row)
        dropped = [
            obj
            for obj in old_objects
            if is_artifact(obj)
            or (args.drop_model_artifacts and is_model_artifact(obj))
            or (args.drop_mixed_script_artifacts and is_mixed_script_artifact(obj))
            or (args.drop_lowercase_name_fragments and is_lowercase_name_fragment(obj))
            or (args.drop_leading_the_duplicates and is_leading_the_duplicate(obj, old_objects))
            or (args.drop_subject_echoes and is_subject_echo(obj, row["SubjectEntity"]))
            or (args.drop_repeated_fragment_artifacts and is_repeated_fragment_artifact(obj))
            or (
                args.drop_parenthetical_duplicate_fragments
                and is_parenthetical_duplicate_fragment(obj, old_objects)
            )
        ]
        kept = []
        expanded_objects: list[str] = []
        for obj in old_objects:
            if is_artifact(obj):
                continue
            if args.drop_model_artifacts and is_model_artifact(obj):
                continue
            if args.drop_mixed_script_artifacts and is_mixed_script_artifact(obj):
                continue
            if args.drop_lowercase_name_fragments and is_lowercase_name_fragment(obj):
                continue
            if args.drop_leading_the_duplicates and is_leading_the_duplicate(obj, old_objects):
                continue
            if args.drop_subject_echoes and is_subject_echo(obj, row["SubjectEntity"]):
                continue
            if args.drop_repeated_fragment_artifacts and is_repeated_fragment_artifact(obj):
                continue
            if args.drop_parenthetical_duplicate_fragments and is_parenthetical_duplicate_fragment(obj, old_objects):
                continue

            if args.expand_json_object_entities:
                expanded = expand_json_object_entities(obj)
                if expanded is not None:
                    expanded_objects.append(obj)
                    kept.extend(expanded)
                    continue

            cleaned = clean_value(obj, args.strip_org_articles)
            if args.strip_leading_the:
                cleaned = clean_leading_the(cleaned)
            kept.append(cleaned)
        deduped = []
        seen = set()
        for obj in kept:
            if obj in seen:
                continue
            seen.add(obj)
            deduped.append(obj)
        article_changed = deduped != [obj for obj in old_objects if not is_artifact(obj)]
        if not dropped and not expanded_objects and not article_changed:
            continue
        row["ObjectEntities"] = deduped
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "dropped_count": len(dropped),
                "dropped": "|".join(dropped + expanded_objects),
                "old": "|".join(old_objects),
                "new": "|".join(deduped),
            }
        )

    write_jsonl(args.output, rows)
    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))

    change_path = args.output.with_suffix(".changes.tsv")
    with change_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["SubjectEntity", "dropped_count", "dropped", "old", "new"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(changes)

    print(f"Wrote {args.output}")
    print(f"Wrote {change_path}")
    print(f"Changed rows: {len(changes)}")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
