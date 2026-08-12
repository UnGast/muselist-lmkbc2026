#!/usr/bin/env python3
"""Evaluate deterministic capacity candidates mined from saved model reasoning."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, parse_float, parse_numeric_candidates, prediction_row, read_jsonl, write_jsonl


NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d{3,6})(?![\w.])")
POLICIES = (
    "final_only",
    "final_plus_alternative_1",
    "final_plus_alternative_2",
    "final_plus_alternative_3",
    "final_plus_alternative_5",
    "final_plus_largest_alternative",
    "alternative_1_only",
    "largest_mentioned_only",
)


def numeric_strings(text: str) -> list[str]:
    values = []
    for match in NUMBER.finditer(text):
        value = parse_float(match.group(0))
        if value is None or value < 100 or value > 500000:
            continue
        values.append(f"{value:.12g}")
    return values


def reasoning_tail(reasoning: str) -> str:
    # Demonstrations precede the target question in every materialized prompt.
    return reasoning.rsplit("Question:", 1)[-1] if "Question:" in reasoning else reasoning


def ranked_alternatives(reasoning: str, final: list[str]) -> list[str]:
    values = numeric_strings(reasoning_tail(reasoning))
    final_keys = {f"{value:.12g}" for item in final if (value := parse_float(item)) is not None}
    positions: dict[str, int] = {}
    counts: Counter[str] = Counter()
    for index, value in enumerate(values):
        if value in final_keys:
            continue
        counts[value] += 1
        positions[value] = index
    return sorted(counts, key=lambda value: (counts[value], positions[value]), reverse=True)


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result = []
    for value in values:
        parsed = parse_float(value)
        key = f"{parsed:.12g}" if parsed is not None else value
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def numeric_keys(values: list[str]) -> set[str]:
    keys = set()
    for value in values:
        parsed = parse_float(value)
        if parsed is not None:
            keys.add(f"{parsed:.12g}")
    return keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-eval", action="store_true", help="Write deterministic candidate files without scoring")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    policy_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in POLICIES}
    audit = []
    for row in read_jsonl(args.responses):
        if row.get("Relation") != "hasCapacity":
            continue
        final = parse_numeric_candidates(final_answer_segment(raw_content(row)))[:1]
        reasoning = str(row.get("reasoning") or "")
        alternatives = ranked_alternatives(reasoning, final)
        mentioned = numeric_strings(reasoning_tail(reasoning))
        largest = [max(mentioned, key=lambda value: float(value))] if mentioned else []
        largest_alt = [max(alternatives, key=lambda value: float(value))] if alternatives else []
        variants = {
            "final_only": final,
            "final_plus_alternative_1": dedupe(final + alternatives[:1]),
            "final_plus_alternative_2": dedupe(final + alternatives[:2]),
            "final_plus_alternative_3": dedupe(final + alternatives[:3]),
            "final_plus_alternative_5": dedupe(final + alternatives[:5]),
            "final_plus_largest_alternative": dedupe(final + largest_alt),
            "alternative_1_only": alternatives[:1],
            "largest_mentioned_only": largest,
        }
        meta = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}
        for name, values in variants.items():
            policy_rows[name].append(prediction_row(meta, values))
        audit.append({
            **meta,
            "final": final,
            "ranked_alternatives": alternatives,
            "mentioned": mentioned,
        })

    gold = read_jsonl(args.gold)
    gold_by_key = {
        (str(row["SubjectEntity"]), str(row["Relation"])): numeric_keys(
            canonical_objects(row)
        )
        for row in gold
        if row.get("Relation") == "hasCapacity"
    }
    oracle_hits = {f"final_plus_top_{k}": 0 for k in range(0, 11)}
    oracle_total = 0
    first_matching_rank: Counter[str] = Counter()
    for row in audit:
        gold_values = gold_by_key.get((row["SubjectEntity"], row["Relation"]), set())
        if not gold_values:
            continue
        oracle_total += 1
        ordered = dedupe(row["final"] + row["ranked_alternatives"])
        matching_positions = [index for index, value in enumerate(ordered) if value in gold_values]
        if matching_positions:
            first_matching_rank[str(matching_positions[0])] += 1
        else:
            first_matching_rank["missing"] += 1
        for k in range(0, 11):
            candidates = dedupe(row["final"] + row["ranked_alternatives"][:k])
            if numeric_keys(candidates) & gold_values:
                oracle_hits[f"final_plus_top_{k}"] += 1
    report = {
        "purpose": "Train-only fixed policies over model-generated post-question capacity reasoning.",
        "policies_predeclared": list(POLICIES),
        "policies": {},
        "train_only_oracle_coverage": {
            "evaluated_rows": oracle_total,
            "hits": oracle_hits,
            "rates": {
                name: (hits / oracle_total if oracle_total else 0.0)
                for name, hits in oracle_hits.items()
            },
            "first_matching_candidate_zero_based_rank": dict(sorted(first_matching_rank.items())),
            "warning": "Diagnostic upper-bound coverage only; gold is never included in prompts or inference artifacts.",
        },
    }
    for name, rows in policy_rows.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        report["policies"][name] = (
            {"predictions": str(path), "rows": len(rows)}
            if args.no_eval
            else evaluate_matching_predictions(rows, gold)
        )
    write_jsonl(args.output_dir / "candidate_audit.jsonl", audit)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
