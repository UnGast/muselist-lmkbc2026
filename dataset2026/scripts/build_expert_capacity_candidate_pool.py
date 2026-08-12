#!/usr/bin/env python3
"""Aggregate capacity candidates surfaced by a same-model expert council."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import parse_float, parse_numeric_candidates, read_jsonl, write_jsonl


NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d{3,6})(?![\w.])")


def normalized(value: str) -> str | None:
    parsed = parse_float(value)
    if parsed is None or parsed < 100 or parsed > 500000:
        return None
    return str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else f"{parsed:.12g}"


def mentioned(reasoning: str) -> list[str]:
    values = []
    for match in NUMBER.finditer(reasoning):
        value = normalized(match.group(0))
        if value is not None:
            values.append(value)
    return values


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--max-candidates", type=int, default=15)
    args = parser.parse_args()

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(args.responses):
        if row.get("Relation") == "hasCapacity":
            grouped[str(row["SubjectEntity"])].append(row)

    predictions = []
    audit = []
    for subject, rows in grouped.items():
        final_support: Counter[str] = Counter()
        expert_support: Counter[str] = Counter()
        total_mentions: Counter[str] = Counter()
        last_seen: dict[str, int] = {}
        roles: dict[str, list[str]] = defaultdict(list)
        sequence = 0
        for row in rows:
            role = str(row.get("expert_role", row.get("sample_index", "unknown")))
            finals = []
            for candidate in parse_numeric_candidates(final_answer_segment(raw_content(row)))[:1]:
                value = normalized(candidate)
                if value is not None:
                    finals.append(value)
                    final_support[value] += 1
            values = mentioned(str(row.get("reasoning") or ""))
            present = set(finals + values)
            for value in values:
                total_mentions[value] += 1
                last_seen[value] = sequence
                sequence += 1
            for value in present:
                expert_support[value] += 1
                roles[value].append(role)

        candidates = sorted(
            expert_support,
            key=lambda value: (
                final_support[value],
                expert_support[value],
                total_mentions[value],
                last_seen.get(value, -1),
                float(value),
            ),
            reverse=True,
        )[: args.max_candidates]
        predictions.append({"SubjectEntity": subject, "Relation": "hasCapacity", "ObjectEntities": candidates})
        audit.append({
            "SubjectEntity": subject,
            "Relation": "hasCapacity",
            "candidates": [
                {
                    "value": value,
                    "final_support": final_support[value],
                    "expert_support": expert_support[value],
                    "total_mentions": total_mentions[value],
                    "roles": sorted(set(roles[value])),
                }
                for value in candidates
            ],
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, predictions)
    audit_path = args.audit_output or args.output.with_suffix(".audit.jsonl")
    write_jsonl(audit_path, audit)
    report = {
        "purpose": "Deterministic candidate pool from same-model expert finals and reasoning only.",
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "audit": str(audit_path),
        "audit_sha256": sha256(audit_path),
        "subjects": len(predictions),
        "max_candidates": args.max_candidates,
        "ordering": ["final_support", "expert_support", "total_mentions", "last_seen", "numeric_value"],
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
