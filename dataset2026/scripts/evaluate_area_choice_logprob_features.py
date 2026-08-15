#!/usr/bin/env python3
"""Cross-fit answer-token confidence features for hasArea candidate replacement."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from crossfit_logprob_abstention import FEATURES, answer_token_features
from evaluate_capacity_choice_logprob_gate import decision_logprob, key, strict_choice
from lmkbc_utils import canonical_objects, evaluate_predictions, read_jsonl, write_jsonl


FEATURE_NAMES = ("decision_logprob", *FEATURES)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(rows: list[dict[str, Any]], gold: list[dict[str, Any]]) -> float:
    return float(evaluate_predictions(rows, gold)["hasArea"]["macro-f1"])


def thresholds(evidence: dict[tuple[str, str], dict[str, Any]], feature: str) -> list[float]:
    values = sorted(
        {
            float(item["features"][feature])
            for item in evidence.values()
            if item["choice"]
            and item["features"] is not None
            and math.isfinite(float(item["features"].get(feature, math.nan)))
        }
    )
    if not values:
        return [math.inf]
    return [math.inf, *reversed([(left + right) / 2 for left, right in zip(values, values[1:])]), -math.inf]


def apply(
    rows: list[dict[str, Any]],
    evidence: dict[tuple[str, str], dict[str, Any]],
    feature: str,
    threshold: float,
) -> tuple[list[dict[str, Any]], int]:
    out = deepcopy(rows)
    changed = 0
    for row in out:
        item = evidence.get(key(row))
        value = (item or {}).get("features", {}).get(feature, math.nan) if item else math.nan
        if not item or not item["choice"] or not math.isfinite(float(value)) or float(value) < threshold:
            continue
        if canonical_objects(row) != item["choice"]:
            row["ObjectEntities"] = item["choice"]
            changed += 1
    return out, changed


def select(
    rows: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    evidence: dict[tuple[str, str], dict[str, Any]],
    feature: str,
) -> tuple[float, float, int]:
    candidates = []
    for threshold in thresholds(evidence, feature):
        prediction, changed = apply(rows, evidence, feature, threshold)
        candidates.append((score(prediction, gold), -changed, threshold, changed))
    best_score, _, threshold, changed = max(candidates)
    return threshold, best_score, changed


def rendered(value: float) -> float | str:
    if value == math.inf:
        return "inf"
    if value == -math.inf:
        return "-inf"
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    gold_all = read_jsonl(args.gold)
    gold_by_key = {key(row): row for row in gold_all}
    rows = [
        row for row in read_jsonl(args.baseline)
        if row.get("Relation") == "hasArea" and key(row) in gold_by_key
    ]
    gold = [gold_by_key[key(row)] for row in rows]
    responses = read_jsonl(args.responses)
    evidence = {}
    for row in responses:
        choice = strict_choice(row)
        answer_features = answer_token_features(row, choice) or {}
        answer_features["decision_logprob"] = decision_logprob(row)
        evidence[key(row)] = {"choice": choice, "features": answer_features}

    reports = {}
    best_oof = None
    best_feature = None
    for feature in FEATURE_NAMES:
        full_threshold, full_score, full_changes = select(rows, gold, evidence, feature)
        oof = deepcopy(rows)
        selected = Counter()
        for held_index, held_row in enumerate(rows):
            train_rows = [row for index, row in enumerate(rows) if index != held_index]
            train_gold = [row for index, row in enumerate(gold) if index != held_index]
            threshold, _, _ = select(train_rows, train_gold, evidence, feature)
            selected[str(rendered(threshold))] += 1
            held_prediction, _ = apply([held_row], evidence, feature, threshold)
            oof[held_index] = held_prediction[0]
        oof_score = score(oof, gold)
        oof_changes = sum(
            canonical_objects(left) != canonical_objects(right)
            for left, right in zip(rows, oof, strict=True)
        )
        reports[feature] = {
            "full_threshold": rendered(full_threshold),
            "full_area_f1": full_score,
            "full_changed_rows": full_changes,
            "oof_area_f1": oof_score,
            "oof_changed_rows": oof_changes,
            "selected_threshold_counts": dict(selected),
        }
        if best_oof is None or (oof_score, -oof_changes, feature) > (best_oof[0], -best_oof[1], best_feature):
            best_oof = (oof_score, oof_changes, oof)
            best_feature = feature

    assert best_oof is not None and best_feature is not None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "best_oof.predictions.jsonl"
    write_jsonl(output, best_oof[2])
    report = {
        "rows": len(rows),
        "baseline_area_f1": score(rows, gold),
        "best_oof_feature": best_feature,
        "best_oof_area_f1": best_oof[0],
        "best_oof_changed_rows": best_oof[1],
        "features": reports,
        "sha256": {"responses": sha256(args.responses), "best_oof_predictions": sha256(output)},
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"report_sha256={sha256(report_path)}")


if __name__ == "__main__":
    main()
