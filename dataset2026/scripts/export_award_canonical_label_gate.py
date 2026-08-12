#!/usr/bin/env python3
"""Canonicalize candidates accepted by the award source round-trip gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import normalize_string, read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"


def accepted(row: dict) -> dict | None:
    try:
        value = json.loads(raw_content(row))
    except (json.JSONDecodeError, TypeError):
        return None
    if value.get("verified") is not True:
        return None
    if normalize_string(str(value.get("reverse_recipient") or "")) != normalize_string(str(row.get("candidate") or "")):
        return None
    return value if str(value.get("edition") or "").strip() and str(value.get("source_key") or "").strip() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = []
    for index, row in enumerate(read_jsonl(args.responses), 1):
        evidence = accepted(row)
        if not evidence:
            continue
        system = (
            "Canonicalize one already-identified entity. Return the exact current English Wikidata label for the "
            "person or entity, preserving its canonical accents, initials, middle names, suffixes, and transliteration. "
            "This is a label-resolution task only: do not judge award membership and do not substitute another person. "
            'Return JSON only: {"canonical_label":string|null}. Use null if the exact label is not specifically remembered. '
            "No browsing, tools, explanations, or alternate labels."
        )
        user = (
            f"Entity surface: {row['candidate']}\n"
            f"Award context: {row['SubjectEntity']}\n"
            f"Edition: {evidence['edition']}\n"
            f"Source record key: {evidence['source_key']}"
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        output.append({
            "request_id": f"award-canonical-label-{index:03d}",
            "row_index": row["row_index"], "candidate_index": row["candidate_index"],
            "SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy",
            "candidate": row["candidate"], "gate_label": row["gate_label"],
            "edition": evidence["edition"], "source_key": evidence["source_key"],
            "model": MODEL, "temperature": 0.0, "max_tokens": 1024, "messages": messages,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"requests": len(output), "true_before": sum(bool(row["gate_label"]) for row in output)}, indent=2))


if __name__ == "__main__":
    main()
