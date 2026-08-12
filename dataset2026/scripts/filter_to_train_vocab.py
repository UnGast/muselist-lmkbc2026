#!/usr/bin/env python3
"""Filter string predictions to relation-specific object vocabularies from train."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    NUMERIC_RELATIONS,
    ROOT,
    evaluate_matching_predictions,
    format_score_table,
    normalize_string,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def aliases_for_object(item: Any) -> list[str]:
    if isinstance(item, list):
        return [str(value) for value in item if str(value).strip()]
    return [str(item)] if str(item).strip() else []


def build_vocab(train_rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    vocab: dict[str, dict[str, str]] = {}
    for row in train_rows:
        relation = row["Relation"]
        rel_vocab = vocab.setdefault(relation, {})
        for item in row.get("ObjectEntities", []):
            aliases = aliases_for_object(item)
            if not aliases:
                continue
            canonical = aliases[0]
            for alias in aliases:
                rel_vocab.setdefault(normalize_string(alias), canonical)
    return vocab


def relaxed_keys(value: str) -> list[str]:
    key = normalize_string(value)
    keys = [key]
    for article in ("the ", "a ", "an "):
        if key.startswith(article):
            keys.append(key[len(article) :])
    return keys


def filter_row(row: dict[str, Any], vocab: dict[str, dict[str, str]], canonicalize: bool) -> dict[str, Any]:
    relation = row["Relation"]
    if relation in NUMERIC_RELATIONS or relation not in vocab:
        return prediction_row(row, [str(value) for value in row.get("ObjectEntities", [])])

    rel_vocab = vocab[relation]
    kept = []
    for value in row.get("ObjectEntities", []):
        text = str(value)
        match = next((rel_vocab[key] for key in relaxed_keys(text) if key in rel_vocab), None)
        if match is not None:
            kept.append(match if canonicalize else text)
    return prediction_row(row, kept)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--relations", default="companyTradesAtStockExchange,countryLandBordersCountry")
    parser.add_argument("--canonicalize", action="store_true", help="Replace matched aliases with the train canonical label")
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    train_rows = read_jsonl(args.train)
    if args.relations:
        allowed = {item.strip() for item in args.relations.split(",") if item.strip()}
        train_rows = [row for row in train_rows if row["Relation"] in allowed]
    vocab = build_vocab(train_rows)

    filtered = [filter_row(row, vocab, args.canonicalize) for row in rows]
    output = args.output or args.predictions.with_suffix(".train_vocab.jsonl")
    write_jsonl(output, filtered)

    if args.gold.exists():
        print("Before")
        print(format_score_table(evaluate_matching_predictions(rows, read_jsonl(args.gold))))
        print("\nAfter")
        print(format_score_table(evaluate_matching_predictions(filtered, read_jsonl(args.gold))))

    manifest = {
        "predictions": str(args.predictions),
        "train": str(args.train),
        "relations": sorted(vocab),
        "canonicalize": args.canonicalize,
        "output": str(output),
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
