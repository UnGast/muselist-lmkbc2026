#!/usr/bin/env python3
"""Strictly import and evaluate set-wise numeric LM-KBC responses."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, format_score_table, parse_float, read_jsonl, write_jsonl


def parse_array(raw: str) -> list[Any]:
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    text = fenced.group(1) if fenced else raw
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < start:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def clean_objects(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if isinstance(item, (str, int, float)) and str(item).strip()]


def render_number(value: float) -> str:
    return str(int(round(value))) if math.isclose(value, round(value), abs_tol=1e-9) else str(value)


def aggregate_contexts(samples: list[list[str]], strategy: str, min_count: int) -> list[str]:
    values = [parsed for sample in samples for raw in sample if (parsed := parse_float(raw)) is not None]
    if not values:
        return []
    if strategy == "median":
        return [render_number(statistics.median(values))]
    if strategy == "mode":
        counts = Counter(values)
        value, count = max(counts.items(), key=lambda item: (item[1], -item[0]))
        return [render_number(value)] if count >= min_count else []

    clusters = []
    for center in sorted(set(values)):
        members = [value for value in values if abs(value - center) <= 0.05 * max(abs(value), abs(center), 1e-12)]
        clusters.append((len(members), -statistics.pstdev(members) if len(members) > 1 else 0.0, center, members))
    count, _, _, members = max(clusters)
    return [render_number(statistics.median(members))] if count >= min_count else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--strategy", choices=("median", "mode", "cluster"), default="median")
    parser.add_argument("--min-count", type=int, default=1)
    args = parser.parse_args()

    samples_by_key: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    batch_audit = []
    for response in read_jsonl(args.responses):
        expected = [str(item) for item in response.get("subjects", [])]
        parsed = parse_array(str(response.get("raw", "")))
        by_subject: dict[str, list[str]] = {}
        duplicates = []
        unexpected = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            subject = str(item.get("SubjectEntity", ""))
            if subject not in expected:
                unexpected.append(subject)
                continue
            if subject in by_subject:
                duplicates.append(subject)
                continue
            by_subject[subject] = clean_objects(item.get("ObjectEntities"))
        for subject in expected:
            samples_by_key[(subject, response["Relation"])].append(by_subject.get(subject, []))
        batch_audit.append({
            "request_id": response.get("request_id"),
            "expected": len(expected),
            "parsed_items": len(parsed),
            "matched": len(by_subject),
            "missing": [subject for subject in expected if subject not in by_subject],
            "duplicates": duplicates,
            "unexpected": unexpected,
            "error": response.get("error", ""),
        })

    predictions = [
        {
            "SubjectEntity": subject,
            "Relation": relation,
            "ObjectEntities": aggregate_contexts(samples, args.strategy, args.min_count),
        }
        for (subject, relation), samples in samples_by_key.items()
    ]
    context_samples = [
        {"SubjectEntity": subject, "Relation": relation, "samples": samples}
        for (subject, relation), samples in samples_by_key.items()
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "predictions.jsonl", predictions)
    write_jsonl(args.output_dir / "context_samples.jsonl", context_samples)
    (args.output_dir / "batch_audit.json").write_text(
        json.dumps(batch_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = evaluate_matching_predictions(predictions, read_jsonl(args.gold))
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "policy.json").write_text(
        json.dumps({"strategy": args.strategy, "min_count": args.min_count}, indent=2) + "\n", encoding="utf-8"
    )
    print(format_score_table(summary))
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
