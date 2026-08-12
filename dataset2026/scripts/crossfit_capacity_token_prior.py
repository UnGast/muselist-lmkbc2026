#!/usr/bin/env python3
"""Cross-fit a deterministic token-conditioned capacity prior."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, prediction_row, read_jsonl, write_jsonl


RELATION = "hasCapacity"
GENERIC = {"stadium", "arena", "sports", "sport", "complex", "field", "ground", "park", "centre", "center", "hall"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fold(subject: str, folds: int) -> int:
    return int(hashlib.sha256(subject.encode()).hexdigest()[:8], 16) % folds


def features(subject: str) -> set[str]:
    normalized = normalize_string(subject)
    words = re.findall(r"[a-z0-9]+", normalized)
    result = {f"word:{word}" for word in words if len(word) >= 3}
    result.update(f"type:{word}" for word in words if word in GENERIC)
    if " in " in normalized:
        _, location = normalized.rsplit(" in ", 1)
        result.update(f"loc:{word}" for word in re.findall(r"[a-z0-9]+", location) if len(word) >= 3)
    return result


class TokenPrior:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.value_counts: Counter[str] = Counter()
        self.feature_value: dict[str, Counter[str]] = defaultdict(Counter)
        for row in rows:
            values = canonical_objects(row)
            if not values:
                continue
            value = values[0].replace(",", "").strip()
            self.value_counts[value] += 1
            for feature in features(row["SubjectEntity"]):
                self.feature_value[feature][value] += 1

    def predict(self, subject: str, prior_weight: float, feature_weight: float, top_k: int) -> list[str]:
        scores = {value: prior_weight * math.log1p(count) for value, count in self.value_counts.items()}
        for feature in features(subject):
            counts = self.feature_value.get(feature)
            if not counts:
                continue
            support = sum(counts.values())
            specificity = 1.0 / math.sqrt(support)
            for value, count in counts.items():
                scores[value] += feature_weight * specificity * count
        ranked = sorted(scores, key=lambda value: (-scores[value], -self.value_counts[value], float(value)))
        return ranked[:top_k]


def score(rows: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    return evaluate_matching_predictions(predictions, rows)[RELATION]


def combine(baseline: list[str], prior: list[str], policy: str) -> list[str]:
    if policy == "replace":
        return prior
    if policy == "fallback_empty":
        return baseline or prior
    if policy == "union":
        output = list(baseline)
        seen = {normalize_string(value) for value in output}
        for value in prior:
            if normalize_string(value) not in seen:
                output.append(value)
                seen.add(normalize_string(value))
        return output
    if policy == "baseline":
        return baseline
    raise ValueError(policy)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--target-baseline", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    train = [row for row in read_jsonl(args.train) if row["Relation"] == RELATION and canonical_objects(row)]
    train_baseline = {}
    if args.baseline:
        train_baseline = {
            (row["SubjectEntity"], row["Relation"]): canonical_objects(row)
            for row in read_jsonl(args.baseline)
            if row["Relation"] == RELATION
        }
    grid = []
    for prior_weight in (0.0, 0.25, 0.5, 1.0, 2.0):
        for feature_weight in (0.5, 1.0, 2.0, 4.0):
            for top_k in (1, 2, 3):
                predictions = []
                for held_out in range(args.folds):
                    fitting = [row for row in train if fold(row["SubjectEntity"], args.folds) != held_out]
                    model = TokenPrior(fitting)
                    for row in train:
                        if fold(row["SubjectEntity"], args.folds) == held_out:
                            predictions.append(prediction_row(row, model.predict(row["SubjectEntity"], prior_weight, feature_weight, top_k)))
                prior_by_key = {(row["SubjectEntity"], row["Relation"]): canonical_objects(row) for row in predictions}
                policies = ("replace", "fallback_empty", "union", "baseline") if train_baseline else ("replace",)
                for policy in policies:
                    combined = [
                        prediction_row(
                            row,
                            combine(
                                train_baseline.get((row["SubjectEntity"], row["Relation"]), []),
                                prior_by_key[(row["SubjectEntity"], row["Relation"])],
                                policy,
                            ),
                        )
                        for row in train
                    ]
                    summary = score(train, combined)
                    grid.append({
                        "prior_weight": prior_weight,
                        "feature_weight": feature_weight,
                        "top_k": top_k,
                        "policy": policy,
                        "macro_f1": summary["macro-f1"],
                        "macro_p": summary["macro-p"],
                        "macro_r": summary["macro-r"],
                    })
    grid.sort(key=lambda row: (row["macro_f1"], row["macro_p"], -row["top_k"]), reverse=True)
    selected = grid[0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets_path = args.targets or args.train
    targets = [row for row in read_jsonl(targets_path) if row["Relation"] == RELATION]
    model = TokenPrior(train)
    target_baseline = {}
    if args.target_baseline:
        target_baseline = {
            (row["SubjectEntity"], row["Relation"]): canonical_objects(row)
            for row in read_jsonl(args.target_baseline)
            if row["Relation"] == RELATION
        }
    predictions = []
    for row in targets:
        prior = model.predict(row["SubjectEntity"], selected["prior_weight"], selected["feature_weight"], selected["top_k"])
        baseline = target_baseline.get((row["SubjectEntity"], row["Relation"]), [])
        predictions.append(prediction_row(row, combine(baseline, prior, selected["policy"])))
    output = args.output_dir / "capacity_token_prior.predictions.jsonl"
    write_jsonl(output, predictions)
    report = {
        "purpose": "Deterministic released-train token-conditioned capacity prior.",
        "guardrail": "Hyperparameters selected by five-fold released-train cross-fitting; no target labels, model calls, retrieval, or external facts.",
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "targets": str(targets_path),
        "targets_sha256": sha256(targets_path),
        "baseline": str(args.baseline) if args.baseline else None,
        "baseline_sha256": sha256(args.baseline) if args.baseline else None,
        "target_baseline": str(args.target_baseline) if args.target_baseline else None,
        "target_baseline_sha256": sha256(args.target_baseline) if args.target_baseline else None,
        "folds": args.folds,
        "selected": selected,
        "grid": grid,
        "predictions": str(output),
        "predictions_sha256": sha256(output),
    }
    if args.targets and canonical_objects(targets[0]):
        report["target_score_for_reporting_only"] = score(targets, predictions)
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "selected": selected, "target_score_for_reporting_only": report.get("target_score_for_reporting_only")}, indent=2))


if __name__ == "__main__":
    main()
