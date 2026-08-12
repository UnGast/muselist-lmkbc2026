#!/usr/bin/env python3
"""Audit deterministic area candidates mined from saved model reasoning."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    parse_float,
    parse_numeric_candidates,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w.])")
TOP_K = (0, 1, 2, 3, 5)


def numeric_key(value: Any) -> str | None:
    parsed = parse_float(value)
    if parsed is None or parsed <= 0 or parsed > 100_000_000:
        return None
    return f"{parsed:.12g}"


def numeric_strings(text: str) -> list[str]:
    values = []
    for match in NUMBER.finditer(text):
        key = numeric_key(match.group(0))
        if key is not None:
            values.append(key)
    return values


def reasoning_tail(reasoning: str) -> str:
    return reasoning.rsplit("Question:", 1)[-1] if "Question:" in reasoning else reasoning


def dedupe(values: list[str]) -> list[str]:
    result = []
    seen = set()
    for value in values:
        key = numeric_key(value)
        if key is not None and key not in seen:
            seen.add(key)
            result.append(key)
    return result


def ranked_alternatives(reasoning: str, final: list[str]) -> list[str]:
    values = numeric_strings(reasoning_tail(reasoning))
    final_keys = set(dedupe(final))
    counts: Counter[str] = Counter()
    positions: dict[str, int] = {}
    for index, value in enumerate(values):
        if value in final_keys:
            continue
        counts[value] += 1
        positions[value] = index
    return sorted(counts, key=lambda value: (counts[value], positions[value]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    policies: dict[str, list[dict[str, Any]]] = {
        f"final_plus_top_{k}": [] for k in TOP_K
    }
    audit = []
    for row in read_jsonl(args.responses):
        if row.get("Relation") != "hasArea":
            continue
        final = dedupe(parse_numeric_candidates(final_answer_segment(raw_content(row)))[:1])
        alternatives = ranked_alternatives(str(row.get("reasoning") or ""), final)
        meta = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}
        for k in TOP_K:
            policies[f"final_plus_top_{k}"].append(prediction_row(meta, dedupe(final + alternatives[:k])))
        audit.append({**meta, "final": final, "ranked_alternatives": alternatives})

    gold = read_jsonl(args.gold)
    gold_by_key = {
        (str(row["SubjectEntity"]), str(row["Relation"])): set(dedupe(canonical_objects(row)))
        for row in gold
        if row.get("Relation") == "hasArea"
    }
    oracle_hits = {f"final_plus_top_{k}": 0 for k in TOP_K}
    first_rank: Counter[str] = Counter()
    for row in audit:
        gold_values = gold_by_key.get((row["SubjectEntity"], row["Relation"]), set())
        ordered = dedupe(row["final"] + row["ranked_alternatives"])
        matches = [index for index, value in enumerate(ordered) if value in gold_values]
        first_rank[str(matches[0]) if matches else "missing"] += 1
        for k in TOP_K:
            if set(dedupe(row["final"] + row["ranked_alternatives"][:k])) & gold_values:
                oracle_hits[f"final_plus_top_{k}"] += 1

    report = {
        "purpose": "Train-only area candidate audit over post-question saved reasoning.",
        "rows": len(audit),
        "policies": {},
        "oracle_coverage": {
            "hits": oracle_hits,
            "rates": {name: hits / len(audit) if audit else 0.0 for name, hits in oracle_hits.items()},
            "first_matching_candidate_zero_based_rank": dict(sorted(first_rank.items())),
            "warning": "Diagnostic only; gold is never included in prompts or inference artifacts.",
        },
    }
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        report["policies"][name] = evaluate_matching_predictions(rows, gold)
    write_jsonl(args.output_dir / "candidate_audit.jsonl", audit)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["oracle_coverage"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
