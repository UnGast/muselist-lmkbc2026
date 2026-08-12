#!/usr/bin/env python3
"""Parse and evaluate assistant-prefill award-recipient ledger continuations."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def clean(value: str) -> str:
    value = re.sub(r"^[-*#\s\"'`]+|[\s\"'`,.;]+$", "", value.strip())
    value = re.sub(r"\s+", " ", value)
    return value


def parse(row: dict) -> list[str]:
    raw = raw_content(row).strip()
    variant = row["variant"]
    values: list[str] = []
    if variant.startswith("wikitext_ledger") or variant.startswith("wikitext_residual") or row.get("allowed_initials"):
        # The first item continues directly after the prefilled '* '.
        chunks = re.split(r"\n\s*[*#-]\s+", raw)
        values = [re.split(r"\n|\[\[Category:|==", chunk, maxsplit=1)[0] for chunk in chunks]
    elif variant.startswith("tsv_ledger") or row.get("time_span"):
        for line in raw.splitlines():
            fields = [field.strip() for field in line.split("\t")]
            if len(fields) >= 2:
                values.append(fields[-1])
            elif fields and not re.fullmatch(r"\d{4}(?:[-–]\d{2,4})?", fields[0]):
                # Some continuations place the first recipient after a prefilled year fragment.
                values.append(fields[0])
    elif variant.startswith("json_ledger"):
        # Providers sometimes restart the assistant-prefilled object instead of
        # continuing after its opening quote. Prefer a valid explicit recipients
        # array; retain the continuation parser for genuine suffix-only output.
        try:
            decoded = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            decoded = None
        if isinstance(decoded, dict) and isinstance(decoded.get("recipients"), list):
            values = [str(value) for value in decoded["recipients"]]
        else:
            first, _, rest = raw.partition('"')
            values.append(first)
            values.extend(re.findall(r'"([^"\n]+)"', rest))
    else:
        # The opening quote is already in the assistant prefill. Capture quoted
        # strings from the continuation, including the first value before its quote.
        first, _, rest = raw.partition('"')
        values.append(first)
        values.extend(re.findall(r'"([^"\n]+)"', rest))
    output = []
    seen = set()
    for value in values:
        value = re.sub(r"^\d{4}(?:[-–]\d{2,4})?\s*[:|,-]\s*", "", value)
        value = re.sub(r"\[\[([^]|]+)(?:\|([^]]+))?\]\]", lambda m: m.group(2) or m.group(1), value)
        value = clean(value)
        folded = value.casefold()
        if not value or folded in seen or len(value) > 160 or value in {']}', ']', '}'}:
            continue
        if re.fullmatch(r"\d{4}(?:[-–]\d{2,4})?", value):
            continue
        seen.add(folded)
        allowed = str(row.get("allowed_initials", ""))
        if allowed:
            first = next((ch for ch in value.upper() if ch.isalpha()), "")
            if first not in allowed:
                continue
        output.append(value)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for row in read_jsonl(args.responses):
        copied = dict(row)
        copied["parsed"] = parse(row)
        rows.append(copied)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    print(json.dumps({"responses": len(rows), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
