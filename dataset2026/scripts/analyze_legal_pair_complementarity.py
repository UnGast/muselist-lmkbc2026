#!/usr/bin/env python3
"""Audit fixed two-model combination policies and a non-candidate oracle ceiling."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    load_official_evaluator,
    normalize_string,
    read_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        normalized = normalize_string(str(value))
        if normalized and normalized not in seen:
            seen.add(normalized)
            out.append(str(value))
    return out


def combine(left: dict[str, Any], right: dict[str, Any], policy: str) -> dict[str, Any]:
    a = canonical_objects(left)
    b = canonical_objects(right)
    if policy == "left":
        values = a
    elif policy == "right":
        values = b
    elif policy == "left_fallback_right":
        values = a or b
    elif policy == "right_fallback_left":
        values = b or a
    elif policy == "union":
        values = dedupe(a + b)
    elif policy == "intersection":
        right_norm = {normalize_string(value) for value in b}
        values = [value for value in a if normalize_string(value) in right_norm]
    else:
        raise ValueError(policy)
    return {
        "SubjectEntity": left["SubjectEntity"],
        "Relation": left["Relation"],
        "ObjectEntities": values,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--left-label", required=True)
    parser.add_argument("--right-label", required=True)
    parser.add_argument("--left-parameters", type=float, required=True)
    parser.add_argument("--right-parameters", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    total_parameters = args.left_parameters + args.right_parameters
    if total_parameters > 32:
        raise SystemExit(f"Illegal pair: {total_parameters}B exceeds 32B")

    left_rows = read_jsonl(args.left)
    right_by_key = {key(row): row for row in read_jsonl(args.right)}
    gold = read_jsonl(args.gold)
    gold_by_key = {key(row): row for row in gold}
    if len(right_by_key) != len(left_rows) or set(right_by_key) != {key(row) for row in left_rows}:
        raise SystemExit("Prediction files do not contain identical unique keys")
    if set(gold_by_key) != set(right_by_key):
        raise SystemExit("Gold keys do not match prediction keys")

    policies = [
        "left",
        "right",
        "left_fallback_right",
        "right_fallback_left",
        "union",
        "intersection",
    ]
    candidates = {
        policy: [combine(row, right_by_key[key(row)], policy) for row in left_rows]
        for policy in policies
    }
    summaries = {
        policy: evaluate_matching_predictions(rows, gold)
        for policy, rows in candidates.items()
    }

    relations = sorted({row["Relation"] for row in gold})
    relation_best: dict[str, str] = {}
    for relation in relations:
        relation_best[relation] = max(
            policies,
            key=lambda policy: (
                summaries[policy][relation]["macro-f1"],
                -policies.index(policy),
            ),
        )
    relation_hindsight = [
        next(
            row
            for row in candidates[relation_best[source["Relation"]]]
            if key(row) == key(source)
        )
        for source in gold
    ]

    evaluator = load_official_evaluator()
    candidate_scores = {
        policy: {
            key(score): score
            for score in evaluator.evaluate_per_sr_pair(
                candidates[policy], gold, evaluator.RELATION_TYPE
            )
        }
        for policy in policies
    }
    oracle_policy_counts = {policy: 0 for policy in policies}
    oracle_rows = []
    for source in gold:
        source_key = key(source)
        selected = max(
            policies,
            key=lambda policy: (
                candidate_scores[policy][source_key]["f1"],
                -policies.index(policy),
            ),
        )
        oracle_policy_counts[selected] += 1
        oracle_rows.append(
            next(row for row in candidates[selected] if key(row) == source_key)
        )

    report = {
        "purpose": "Diagnostic only; relation hindsight and row oracle are not promotion candidates.",
        "left": {"label": args.left_label, "path": str(args.left), "sha256": sha256(args.left), "parameters_b": args.left_parameters},
        "right": {"label": args.right_label, "path": str(args.right), "sha256": sha256(args.right), "parameters_b": args.right_parameters},
        "total_parameters_b": total_parameters,
        "gold": {"path": str(args.gold), "sha256": sha256(args.gold)},
        "fixed_policies": {
            policy: {
                "macro_f1": summaries[policy]["*** All Relations ***"]["macro-f1"],
                "relations": {
                    relation: summaries[policy][relation]["macro-f1"]
                    for relation in relations
                },
            }
            for policy in policies
        },
        "relation_hindsight": {
            "choices": relation_best,
            "summary": evaluate_matching_predictions(relation_hindsight, gold),
        },
        "row_oracle_non_candidate": {
            "policy_counts": oracle_policy_counts,
            "summary": evaluate_matching_predictions(oracle_rows, gold),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
