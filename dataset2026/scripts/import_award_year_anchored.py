#!/usr/bin/env python3
"""Extract and aggregate recipient names from award recipient-year responses."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, format_score_table, normalize_string, read_jsonl, write_jsonl


def parse_json(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(raw[start : end + 1])
                return value if isinstance(value, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def extract(raw: str) -> list[str]:
    candidates = parse_json(raw).get("Candidates", [])
    result = []
    seen = set()
    if not isinstance(candidates, list):
        return result
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        recipient = candidate.get("recipient")
        year = candidate.get("year")
        if not isinstance(recipient, str) or not recipient.strip():
            continue
        if isinstance(year, str) and year.isdigit():
            year = int(year)
        if not isinstance(year, int) or not 1000 <= year <= 2100:
            continue
        key = normalize_string(recipient)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(recipient.strip())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-count", type=int, choices=[1, 2, 3], default=2)
    args = parser.parse_args()

    grouped: dict[tuple[int, str], list[list[str]]] = defaultdict(list)
    raw_rows = []
    for row in read_jsonl(args.responses):
        parsed = extract(str(row.get("raw", "")))
        grouped[(int(row["row_index"]), row["SubjectEntity"])].append(parsed)
        raw_rows.append({
            "request_id": row["request_id"],
            "SubjectEntity": row["SubjectEntity"],
            "sample_index": row["sample_index"],
            "parsed": parsed,
            "raw": row.get("raw", ""),
        })

    predictions = []
    for (_, subject), samples in sorted(grouped.items()):
        counts: Counter[str] = Counter()
        surface: dict[str, str] = {}
        for sample in samples:
            for value in sample:
                key = normalize_string(value)
                counts[key] += 1
                surface.setdefault(key, value)
        objects = [surface[key] for key, count in counts.most_common() if count >= args.min_count]
        predictions.append({"SubjectEntity": subject, "Relation": "awardWonBy", "ObjectEntities": objects})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "raw.jsonl", raw_rows)
    write_jsonl(args.output_dir / "predictions.jsonl", predictions)
    summary = evaluate_matching_predictions(predictions, read_jsonl(args.gold))
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(format_score_table(summary))
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
