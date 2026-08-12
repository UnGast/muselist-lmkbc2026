#!/usr/bin/env python3
"""Apply deterministic cleanup filters to prediction JSONL files."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from lmkbc_utils import (
    ROOT,
    evaluate_matching_predictions,
    format_score_table,
    normalize_string,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


MALFORMED_JSON_CHARS = set("{}[]")
US_MARKERS = (" inc", " corp", " corporation", " co", " company", " group", " holdings", " international")
UK_MARKERS = (" plc", " p.l.c", " limited", " group", " holdings")
KOREA_MARKERS = ("korea", "korean", "kosdaq")
EU_LOCAL_MARKERS = (
    "plc",
    "limited",
    "group",
    "gmbh",
    " ag",
    " se",
    "deutsche",
    "benz",
    "london",
    "uk",
    "british",
    "koncar",
)
ITALY_MARKERS = ("ital", "milano", "milan")
CHINA_HK_MARKERS = ("china", "hong kong", "holdings", "limited")
JAPAN_MARKERS = ("japan", "japanese", "co.,ltd", "co., ltd", "kabushiki", "tokyo", "toei", "kajima")
STOCK_EXCHANGE_ALIASES = {
    "bse": "Bombay Stock Exchange",
    "nse": "National Stock Exchange of India",
    "nyse": "New York Stock Exchange",
    "nasdaq stock market": "Nasdaq",
    "korea exchange kosdaq": "Korea Exchange (Kosdaq)",
    "borsa italiana": "Italian Stock Exchange",
    "bolsa de chile": "Santiago Stock Exchange",
    "bolsa de santiago": "Santiago Stock Exchange",
}
NO_LAND_BORDER_SUBJECTS = {
    "Antigua and Barbuda",
    "Australia",
    "Bahamas",
    "Bahrain",
    "Barbados",
    "Cape Verde",
    "Comoros",
    "Cuba",
    "Cyprus",
    "Dominica",
    "Federated States of Micronesia",
    "Fiji",
    "Grenada",
    "Iceland",
    "Ireland",
    "Jamaica",
    "Japan",
    "Kiribati",
    "Madagascar",
    "Madeira",
    "Maldives",
    "Malta",
    "Marshall Islands",
    "Mauritius",
    "Nauru",
    "New Zealand",
    "Palau",
    "Philippines",
    "Saint Kitts and Nevis",
    "Saint Lucia",
    "Saint Vincent and the Grenadines",
    "Samoa",
    "São Tomé and Príncipe",
    "Seychelles",
    "Singapore",
    "Solomon Islands",
    "Sri Lanka",
    "Tonga",
    "Trinidad and Tobago",
    "Tuvalu",
    "Vanuatu",
}


def is_wrapped_in_quotes(value: str) -> bool:
    stripped = value.strip()
    if len(stripped) < 2:
        return False
    return stripped[0] in {'"', "'"} and stripped[-1] == stripped[0]


def unwrap_quotes(value: str) -> str:
    stripped = value.strip()
    if is_wrapped_in_quotes(stripped):
        return stripped[1:-1].strip()
    return value


def clean_malformed_award(value: str) -> bool:
    """Drop parser artifacts seen in noisy award generations."""
    stripped = value.strip()
    if not stripped:
        return False
    if len(stripped) <= 2:
        return False
    if any(char in stripped for char in MALFORMED_JSON_CHARS):
        return False
    if stripped.startswith(('"', "'")):
        return False
    if "ObjectEntities" in stripped:
        return False
    if re.match(r"^20\d\d\s+AAAI Fellow$", stripped):
        return False
    return True


def clean_personish_award_artifact(value: str) -> bool:
    """Drop award recipient strings that are malformed initial/name loops."""
    stripped = value.strip()
    normalized = normalize_string(stripped)
    if len(stripped) > 120:
        return False
    tokens = normalized.split()
    if sum(1 for token in tokens if len(token) == 1) >= 4:
        return False
    for token in set(tokens):
        if len(token) == 1 and tokens.count(token) >= 3:
            return False
    return True


def clean_award_explanatory_artifact(value: str) -> bool:
    """Drop explanatory/self-correction fragments from award recipient lists."""
    normalized = normalize_string(value)
    bad_fragments = {
        "actually",
        "apologize",
        "correct list",
        "correcting",
        "final attempt",
        "having trouble",
        "let me",
        "looking at the full list",
        "must be precise",
        "must ensure",
        "not a winner",
        "objectentities",
        "outside north america",
        "previous output",
        "specific constraint",
        "the prompt asks",
        "the winners are",
        "verified list",
        "wait",
    }
    if any(fragment in normalized for fragment in bad_fragments):
        return False
    if normalized.startswith("cleaned list of") or normalized.startswith("accurate list of"):
        return False
    return True


def should_keep(value: str, relation: str, mode: str) -> bool:
    if mode == "malformed_awards" and relation == "awardWonBy":
        return clean_malformed_award(value)
    if mode == "award_personish_artifacts" and relation == "awardWonBy":
        return clean_personish_award_artifact(value)
    if mode == "award_explanatory_artifacts" and relation == "awardWonBy":
        return clean_award_explanatory_artifact(value)
    return True


def border_allowed_names(input_paths: list[Path]) -> set[str]:
    """Country/territory vocabulary derived only from released challenge files."""
    allowed: set[str] = set()
    for path in input_paths:
        if not path.exists():
            continue
        for row in read_jsonl(path):
            if row["Relation"] != "countryLandBordersCountry":
                continue
            allowed.add(normalize_string(row["SubjectEntity"]))
            for item in row.get("ObjectEntities", []):
                values = item if isinstance(item, list) else [item]
                for value in values:
                    allowed.add(normalize_string(str(value)))
    return allowed


def clean_rows(rows: list[dict], mode: str, border_vocab: set[str]) -> list[dict]:
    border_prediction_index = {
        normalize_string(row["SubjectEntity"]): {normalize_string(value) for value in row.get("ObjectEntities", [])}
        for row in rows
        if row["Relation"] == "countryLandBordersCountry"
    }
    cleaned = []
    for row in rows:
        relation = row["Relation"]
        objects = []
        raw_objects = [str(value) for value in row.get("ObjectEntities", [])]
        if mode == "border_no_land_subjects" and relation == "countryLandBordersCountry":
            if row["SubjectEntity"] in NO_LAND_BORDER_SUBJECTS:
                cleaned.append(prediction_row(row, []))
                continue
        for value in row.get("ObjectEntities", []):
            value = str(value)
            if mode == "stock_exchange_aliases" and relation == "companyTradesAtStockExchange":
                value = STOCK_EXCHANGE_ALIASES.get(normalize_string(value), value)
            if not should_keep(value, relation, mode):
                continue
            if mode == "stock_drop_multi_nasdaq" and relation == "companyTradesAtStockExchange":
                if len(raw_objects) > 1 and normalize_string(value) == "nasdaq":
                    continue
            if mode == "stock_prune_multi_exchange" and relation == "companyTradesAtStockExchange":
                subject = row["SubjectEntity"].lower()
                if normalize_string(value) == "korea exchange kosdaq" and not any(marker in subject for marker in KOREA_MARKERS):
                    continue
                if len(raw_objects) <= 1:
                    objects.append(value)
                    continue
                if normalize_string(value) == "nasdaq":
                    continue
                if value == "London Stock Exchange" and not any(marker in subject for marker in UK_MARKERS):
                    continue
                if value == "New York Stock Exchange" and not any(marker in subject for marker in US_MARKERS):
                    continue
            if mode == "stock_prune_market_artifacts" and relation == "companyTradesAtStockExchange":
                normalized_value = normalize_string(value)
                normalized_objects = {normalize_string(raw_value) for raw_value in raw_objects}
                subject = row["SubjectEntity"].lower()
                if normalized_value == "nasdaq" and "new york stock exchange" in normalized_objects:
                    continue
                if normalized_value in {"bats", "otc markets group"} and len(raw_objects) > 1:
                    continue
                if (
                    len(raw_objects) > 1
                    and normalized_value in {"frankfurt stock exchange", "london stock exchange"}
                    and not any(marker in subject for marker in EU_LOCAL_MARKERS)
                ):
                    continue
            if mode == "stock_prune_cross_listing_artifacts" and relation == "companyTradesAtStockExchange":
                normalized_value = normalize_string(value)
                normalized_objects = {normalize_string(raw_value) for raw_value in raw_objects}
                subject = row["SubjectEntity"].lower()
                if len(raw_objects) > 1:
                    if (
                        "italian stock exchange" in normalized_objects
                        and normalized_value in {"euronext amsterdam", "euronext brussels", "euronext paris"}
                        and not any(marker in subject for marker in ("amsterdam", "brussels", "paris", "belg", "france"))
                    ):
                        continue
                    if (
                        "hong kong stock exchange" in normalized_objects
                        and normalized_value in {"shanghai stock exchange", "shenzhen stock exchange"}
                        and any(marker in subject for marker in CHINA_HK_MARKERS)
                    ):
                        continue
                    if (
                        "tokyo stock exchange" in normalized_objects
                        and normalized_value in {"new york stock exchange", "nasdaq"}
                        and any(marker in subject for marker in JAPAN_MARKERS)
                    ):
                        continue
            if mode == "award_drop_subject" and relation == "awardWonBy":
                if normalize_string(value) == normalize_string(row["SubjectEntity"]):
                    continue
            if mode == "award_drop_artifacts" and relation == "awardWonBy":
                normalized_value = normalize_string(value)
                if "(" in value and ("again" in normalized_value or "third time" in normalized_value):
                    continue
            if mode == "award_unwrap_quotes" and relation == "awardWonBy":
                value = unwrap_quotes(value)
            if mode == "award_drop_wrapped_quotes" and relation == "awardWonBy":
                if is_wrapped_in_quotes(value):
                    continue
            if mode == "border_released_vocab" and relation == "countryLandBordersCountry":
                if is_wrapped_in_quotes(value):
                    continue
                normalized_value = normalize_string(value)
                if normalized_value == normalize_string(row["SubjectEntity"]):
                    continue
                if normalized_value not in border_vocab:
                    continue
            if mode == "border_prediction_symmetry" and relation == "countryLandBordersCountry":
                normalized_value = normalize_string(value)
                normalized_subject = normalize_string(row["SubjectEntity"])
                if normalized_value in border_prediction_index and normalized_subject not in border_prediction_index[normalized_value]:
                    continue
            objects.append(value)
        cleaned.append(prediction_row(row, objects))
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=[
            "malformed_awards",
            "border_released_vocab",
            "border_prediction_symmetry",
            "stock_drop_multi_nasdaq",
            "stock_prune_multi_exchange",
            "stock_prune_market_artifacts",
            "stock_prune_cross_listing_artifacts",
            "award_drop_subject",
            "award_drop_artifacts",
            "award_unwrap_quotes",
            "award_drop_wrapped_quotes",
            "award_personish_artifacts",
            "award_explanatory_artifacts",
            "border_no_land_subjects",
            "stock_exchange_aliases",
        ],
        default="malformed_awards",
    )
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--test", type=Path, default=ROOT / "data" / "test.jsonl")
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    border_vocab = border_allowed_names([args.train, args.input, args.test]) if args.mode == "border_released_vocab" else set()
    cleaned = clean_rows(rows, args.mode, border_vocab)

    write_jsonl(args.output, cleaned)
    if args.gold.exists():
        before = evaluate_matching_predictions(rows, read_jsonl(args.gold))
        after = evaluate_matching_predictions(cleaned, read_jsonl(args.gold))
        print("Before")
        print(format_score_table(before))
        print()
        print("After")
        print(format_score_table(after))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
