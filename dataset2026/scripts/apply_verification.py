#!/usr/bin/env python3
"""Apply verifier responses to a candidate prediction file."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import ROOT, evaluate_matching_predictions, format_score_table, prediction_row, read_jsonl, write_jsonl


def parse_valid(raw: str) -> bool:
    text = raw.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("valid"), bool):
            return parsed["valid"]
    except json.JSONDecodeError:
        pass
    lowered = text.lower()
    if re.search(r"\btrue\b|\byes\b|\bvalid\b|\bcorrect\b", lowered):
        if not re.search(r"\bfalse\b|\bno\b|\binvalid\b|\bincorrect\b", lowered):
            return True
    return False


def response_content(row: dict) -> str:
    for key in ("raw", "content", "response", "completion", "text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    choices = row.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = message.get("content")
        if isinstance(content, str):
            return content
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("verification_responses", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-numeric", action="store_true", default=True)
    args = parser.parse_args()

    verdicts = defaultdict(dict)
    for row in read_jsonl(args.verification_responses):
        subject = row["SubjectEntity"]
        relation = row["Relation"]
        candidate = row["candidate"]
        verdicts[(subject, relation)][candidate] = parse_valid(response_content(row))

    filtered = []
    for row in read_jsonl(args.predictions):
        key = (row["SubjectEntity"], row["Relation"])
        if args.keep_numeric and row["Relation"] in {"hasArea", "hasCapacity"}:
            filtered.append(row)
            continue
        objects = [obj for obj in row.get("ObjectEntities", []) if verdicts.get(key, {}).get(obj, False)]
        filtered.append(prediction_row(row, objects))

    write_jsonl(args.output, filtered)
    if args.gold.exists():
        summary = evaluate_matching_predictions(filtered, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
