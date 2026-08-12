#!/usr/bin/env python3
"""Deterministically reconstruct and score numeric values from anchor comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import RELATION_TYPE, evaluate_per_sr_pair, macro_average_per_relation
from import_responses import raw_content
from lmkbc_utils import canonical_objects, parse_float, read_jsonl, write_jsonl


CHOICES = ("target_smaller", "approximately_equal", "target_larger")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_json_object(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def expected_choice(candidate: float, anchor: float) -> str:
    ratio = candidate / anchor
    if ratio < 0.8:
        return "target_smaller"
    if ratio <= 1.25:
        return "approximately_equal"
    return "target_larger"


def ordinal_estimate(observations: list[tuple[float, str]], ratio_grid: list[float]) -> tuple[float | None, int]:
    if not observations:
        return None, 0
    anchors = sorted({anchor for anchor, _ in observations})
    candidates = [anchors[0] / 2, *anchors, anchors[-1] * 2]
    candidates.extend(math.sqrt(left * right) for left, right in zip(anchors, anchors[1:]))
    if ratio_grid:
        candidates.extend(anchor * ratio for anchor in anchors for ratio in ratio_grid)
    candidates = sorted(set(candidates))
    scored = []
    for candidate in candidates:
        disagreements = sum(expected_choice(candidate, anchor) != choice for anchor, choice in observations)
        scored.append((disagreements, candidate))
    best_disagreements = min(score for score, _ in scored)
    best = [candidate for score, candidate in scored if score == best_disagreements]
    return math.exp(median([math.log(value) for value in best])), best_disagreements


def ratio_estimate(observations: list[tuple[float, float]]) -> float | None:
    estimates = [anchor * ratio for anchor, ratio in observations if anchor > 0 and ratio > 0]
    return math.exp(median([math.log(value) for value in estimates])) if estimates else None


def ordinal_disagreements(candidate: float, observations: list[tuple[float, str]]) -> int:
    return sum(expected_choice(candidate, anchor) != choice for anchor, choice in observations)


def ratio_ordinal_estimate(
    ratio_observations: list[tuple[float, float]], ordinal_observations: list[tuple[float, str]]
) -> float | None:
    candidates = [anchor * ratio for anchor, ratio in ratio_observations if anchor > 0 and ratio > 0]
    if not candidates:
        return None
    scored = [(ordinal_disagreements(candidate, ordinal_observations), candidate) for candidate in candidates]
    best_score = min(score for score, _ in scored)
    best = [candidate for score, candidate in scored if score == best_score]
    return math.exp(median([math.log(value) for value in best]))


def prediction_row(subject: str, relation: str, values: list[float]) -> dict[str, Any]:
    rendered = []
    seen = set()
    for value in values:
        text = f"{value:.8g}"
        if text not in seen:
            seen.add(text)
            rendered.append(text)
    return {"SubjectEntity": subject, "Relation": relation, "ObjectEntities": rendered}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()

    responses = read_jsonl(args.responses)
    ratio_grid = next((row.get("ratio_grid") for row in responses if row.get("ratio_grid")), [])
    grouped: dict[tuple[str, str], dict[str, list[Any]]] = defaultdict(lambda: {"ordinal": [], "ratio": []})
    parse_errors = []
    for row in responses:
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        parsed = parse_json_object(raw_content(row))
        anchor = float(row["anchor_value"])
        if row.get("mode") == "anchor_ordinal":
            choice = str(parsed.get("choice", ""))
            if choice in CHOICES:
                grouped[key]["ordinal"].append((anchor, choice))
            else:
                parse_errors.append(row.get("request_id"))
        elif row.get("mode") == "anchor_ratio":
            try:
                ratio = float(parsed.get("ratio"))
            except (TypeError, ValueError):
                parse_errors.append(row.get("request_id"))
                continue
            if ratio in ratio_grid:
                grouped[key]["ratio"].append((anchor, ratio))
            else:
                parse_errors.append(row.get("request_id"))

    policies: dict[str, list[dict[str, Any]]] = {
        name: []
        for name in (
            "ordinal",
            "ratio",
            "ratio_ordinal_selector",
            "ratio_candidate_union",
            "geometric_consensus",
            "two_candidate_union",
        )
    }
    for width in (1, 2, 3, 5):
        policies[f"nearest_anchor_k{width}"] = []
        if args.baseline:
            policies[f"baseline_nearest_anchor_k{width}"] = []
    baseline_map = {
        (row["SubjectEntity"], row["Relation"]): row
        for row in read_jsonl(args.baseline)
    } if args.baseline else {}
    diagnostics = []
    for (subject, relation), observations in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        ordinal, disagreements = ordinal_estimate(observations["ordinal"], ratio_grid)
        ratio = ratio_estimate(observations["ratio"])
        ratio_candidates = [anchor * value for anchor, value in observations["ratio"]]
        ratio_ordinal = ratio_ordinal_estimate(observations["ratio"], observations["ordinal"])
        if ordinal is not None:
            policies["ordinal"].append(prediction_row(subject, relation, [ordinal]))
        if ratio is not None:
            policies["ratio"].append(prediction_row(subject, relation, [ratio]))
        if ratio_ordinal is not None:
            policies["ratio_ordinal_selector"].append(prediction_row(subject, relation, [ratio_ordinal]))
        if ratio_candidates:
            policies["ratio_candidate_union"].append(prediction_row(subject, relation, ratio_candidates))
        values = [value for value in (ordinal, ratio) if value is not None]
        if values:
            consensus = math.exp(sum(math.log(value) for value in values) / len(values))
            policies["geometric_consensus"].append(prediction_row(subject, relation, [consensus]))
            policies["two_candidate_union"].append(prediction_row(subject, relation, values))
        if ordinal is not None:
            anchors = sorted({anchor for anchor, _ in observations["ordinal"]})
            ranked_anchors = sorted(anchors, key=lambda value: (abs(math.log(value / ordinal)), value))
            for width in (1, 2, 3, 5):
                nearest = ranked_anchors[:width]
                policies[f"nearest_anchor_k{width}"].append(prediction_row(subject, relation, nearest))
                if args.baseline:
                    base_values = [
                        value
                        for raw in canonical_objects(baseline_map.get((subject, relation), {}))
                        if (value := parse_float(raw)) is not None
                    ]
                    policies[f"baseline_nearest_anchor_k{width}"].append(
                        prediction_row(subject, relation, base_values + nearest)
                    )
        diagnostics.append(
            {
                "SubjectEntity": subject,
                "Relation": relation,
                "ordinal_estimate": ordinal,
                "ordinal_disagreements": disagreements,
                "ratio_estimate": ratio,
                "ratio_ordinal_estimate": ratio_ordinal,
                "ordinal_observations": observations["ordinal"],
                "ratio_observations": observations["ratio"],
            }
        )

    gold_all = read_jsonl(args.gold)
    target_keys = set(grouped)
    gold = [row for row in gold_all if (row["SubjectEntity"], row["Relation"]) in target_keys]
    gold_by_key = {(row["SubjectEntity"], row["Relation"]): row for row in gold}

    signal_by_relation: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "ordinal_total": 0,
            "ordinal_correct": 0,
            "ratio_total": 0,
            "ratio_within_5pct": 0,
            "ratio_within_10pct": 0,
            "ratio_within_25pct": 0,
            "targets": 0,
            "targets_with_any_ratio_within_5pct": 0,
        }
    )
    for row in diagnostics:
        relation = row["Relation"]
        gold_row = gold_by_key[(row["SubjectEntity"], relation)]
        gold_objects = canonical_objects(gold_row)
        gold_value = parse_float(gold_objects[0]) if gold_objects else None
        if gold_value is None or gold_value <= 0:
            continue
        signal = signal_by_relation[relation]
        signal["targets"] += 1
        for anchor, choice in row["ordinal_observations"]:
            signal["ordinal_total"] += 1
            signal["ordinal_correct"] += int(expected_choice(gold_value, float(anchor)) == choice)
        target_hit = False
        for anchor, ratio_choice in row["ratio_observations"]:
            estimate = float(anchor) * float(ratio_choice)
            relative_error = abs(estimate - gold_value) / gold_value
            signal["ratio_total"] += 1
            signal["ratio_within_5pct"] += int(relative_error <= 0.05)
            signal["ratio_within_10pct"] += int(relative_error <= 0.10)
            signal["ratio_within_25pct"] += int(relative_error <= 0.25)
            target_hit = target_hit or relative_error <= 0.05
        signal["targets_with_any_ratio_within_5pct"] += int(target_hit)
    for signal in signal_by_relation.values():
        signal["ordinal_accuracy"] = signal["ordinal_correct"] / signal["ordinal_total"] if signal["ordinal_total"] else 0.0
        for tolerance in (5, 10, 25):
            key = f"ratio_within_{tolerance}pct"
            signal[f"{key}_rate"] = signal[key] / signal["ratio_total"] if signal["ratio_total"] else 0.0
        signal["target_any_5pct_rate"] = (
            signal["targets_with_any_ratio_within_5pct"] / signal["targets"] if signal["targets"] else 0.0
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = {}
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        scores = evaluate_per_sr_pair(rows, gold, RELATION_TYPE)
        reports[name] = {
            "predictions": str(path),
            "predictions_sha256": sha256(path),
            "summary": macro_average_per_relation(scores),
        }

    baseline_report = None
    if args.baseline:
        baseline_by_key = {
            (row["SubjectEntity"], row["Relation"]): row for row in read_jsonl(args.baseline)
        }
        baseline = [
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "ObjectEntities": canonical_objects(baseline_by_key.get((row["SubjectEntity"], row["Relation"]), {})),
            }
            for row in gold
        ]
        scores = evaluate_per_sr_pair(baseline, gold, RELATION_TYPE)
        baseline_report = macro_average_per_relation(scores)

    diagnostics_path = args.output_dir / "diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n")
    report = {
        "purpose": "Train-only anchor-comparison gate; policies were declared before scoring.",
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "gold_sha256": sha256(args.gold),
        "target_rows": len(gold),
        "response_rows": len(responses),
        "parse_error_count": len(parse_errors),
        "parse_error_request_ids": parse_errors,
        "signal_diagnostics": dict(signal_by_relation),
        "baseline_summary": baseline_report,
        "policies": reports,
        "diagnostics": str(diagnostics_path),
        "diagnostics_sha256": sha256(diagnostics_path),
    }
    report_path = args.output_dir / "anchor_comparison_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
