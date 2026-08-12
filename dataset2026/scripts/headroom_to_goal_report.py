#!/usr/bin/env python3
"""Report official-score headroom to a target macro-F1.

The report is diagnostic only: perfect-relation and row-oracle rows use
validation labels and must not be promoted as candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, read_jsonl


RELATIONS = [
    "awardWonBy",
    "companyTradesAtStockExchange",
    "countryLandBordersCountry",
    "hasArea",
    "hasCapacity",
    "personHasCityOfDeath",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--target", type=float, default=0.70)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--row-oracle",
        action="append",
        default=[],
        metavar="RELATION=PATH",
        help="Optional diagnostic row-oracle JSONL for a relation.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def parse_relation_paths(values: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values:
        relation, sep, path = value.partition("=")
        if not sep or relation not in RELATIONS:
            raise SystemExit(f"Expected RELATION=PATH with a known relation, got {value!r}")
        out[relation] = Path(path)
    return out


def replace_relations(
    baseline_rows: list[dict[str, Any]],
    replacements: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    indexes = {relation: {key(row): row for row in rows} for relation, rows in replacements.items()}
    out = []
    for row in baseline_rows:
        relation = row["Relation"]
        if relation in indexes:
            out.append(indexes[relation][key(row)])
        else:
            out.append(row)
    return out


def rows_for_relation(rows: list[dict[str, Any]], relation: str) -> list[dict[str, Any]]:
    return [row for row in rows if row["Relation"] == relation]


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    gold_by_relation = {relation: rows_for_relation(gold_rows, relation) for relation in RELATIONS}
    baseline_summary = evaluate_matching_predictions(baseline_rows, gold_rows)
    baseline_macro = baseline_summary["*** All Relations ***"]["macro-f1"]

    perfect_relation = {}
    for relation in RELATIONS:
        candidate_rows = replace_relations(baseline_rows, {relation: gold_by_relation[relation]})
        summary = evaluate_matching_predictions(candidate_rows, gold_rows)
        perfect_relation[relation] = {
            "baseline_relation_f1": baseline_summary[relation]["macro-f1"],
            "macro_f1_if_relation_perfect": summary["*** All Relations ***"]["macro-f1"],
            "official_macro_gain": summary["*** All Relations ***"]["macro-f1"] - baseline_macro,
        }

    pair_gains = []
    for rel_a, rel_b in combinations(RELATIONS, 2):
        candidate_rows = replace_relations(
            baseline_rows,
            {rel_a: gold_by_relation[rel_a], rel_b: gold_by_relation[rel_b]},
        )
        macro = evaluate_matching_predictions(candidate_rows, gold_rows)["*** All Relations ***"]["macro-f1"]
        pair_gains.append(
            {
                "relations": [rel_a, rel_b],
                "macro_f1_if_perfect": macro,
                "official_macro_gain": macro - baseline_macro,
                "reaches_target": macro >= args.target,
            }
        )
    pair_gains.sort(key=lambda row: row["macro_f1_if_perfect"], reverse=True)

    row_oracle_paths = parse_relation_paths(args.row_oracle)
    row_oracles = {}
    for relation, path in row_oracle_paths.items():
        rows = read_jsonl(path)
        candidate_rows = replace_relations(baseline_rows, {relation: rows_for_relation(rows, relation)})
        summary = evaluate_matching_predictions(candidate_rows, gold_rows)
        row_oracles[relation] = {
            "path": str(path),
            "sha256": sha256(path),
            "relation_f1": summary[relation]["macro-f1"],
            "macro_f1_if_used": summary["*** All Relations ***"]["macro-f1"],
            "official_macro_gain": summary["*** All Relations ***"]["macro-f1"] - baseline_macro,
            "non_candidate_reason": "Uses validation labels row-by-row to choose among saved outputs.",
        }

    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "target_macro_f1": args.target,
        "baseline_macro_f1": baseline_macro,
        "gap_to_target": args.target - baseline_macro,
        "baseline_relation_metrics": {
            relation: {
                "macro_f1": baseline_summary[relation]["macro-f1"],
                "macro_p": baseline_summary[relation]["macro-p"],
                "macro_r": baseline_summary[relation]["macro-r"],
                "avg_predictions": baseline_summary[relation]["avg. #preds"],
                "empty_predictions": baseline_summary[relation]["#empty preds"],
            }
            for relation in RELATIONS
        },
        "perfect_relation_headroom": dict(
            sorted(
                perfect_relation.items(),
                key=lambda item: item[1]["official_macro_gain"],
                reverse=True,
            )
        ),
        "top_pair_perfect_headroom": pair_gains,
        "row_oracle_diagnostics": row_oracles,
        "interpretation": [
            "The target is not reached by the current candidate.",
            "Perfect-relation and row-oracle diagnostics use validation labels and are not submission candidates.",
            "If a perfect single relation can reach the target, that relation is a sufficient strategic focus; otherwise multiple weak relations need new legal closed-book signal.",
            "Saved row-oracle gains indicate upper bounds of already-saved artifacts, not legal generalization.",
        ],
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output)}, indent=2))


if __name__ == "__main__":
    main()
