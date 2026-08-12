#!/usr/bin/env python3
"""Cross-fit deterministic capacity candidate sets from released training labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, parse_float, read_jsonl, write_jsonl


RELATION = "hasCapacity"
TYPE_PATTERNS = [
    ("arena", r"\barena\b"),
    ("stadium", r"\bstadium\b|\bestadio\b|\bstade\b|\bstadion\b"),
    ("field", r"\bfield\b"),
    ("park", r"\bpark\b"),
    ("center", r"\bcent(?:er|re)\b|\bcomplex\b"),
    ("hall", r"\bhall\b"),
    ("ground", r"\bground\b"),
    ("track", r"\btrack\b|\bvelodrome\b"),
    ("rink", r"\brink\b|\bhockey\b"),
    ("gym", r"\bgym(?:nasium)?\b"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_fold(subject: str, folds: int) -> int:
    digest = hashlib.sha256(subject.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % folds


def venue_type(subject: str) -> str:
    base = subject.split(" in ", 1)[0].casefold()
    for name, pattern in TYPE_PATTERNS:
        if re.search(pattern, base):
            return name
    return "other"


def gold_value(row: dict[str, Any]) -> float:
    values = [parse_float(value) for value in canonical_objects(row)]
    numbers = [value for value in values if value is not None and value > 0]
    if not numbers:
        raise ValueError(f"No positive numeric gold for {row['SubjectEntity']}")
    return float(numbers[0])


def covers(candidate: float, target: float) -> bool:
    return abs(candidate - target) / target <= 0.05


def fit_candidate_set(rows: list[dict[str, Any]], max_candidates: int) -> list[float]:
    targets = [gold_value(row) for row in rows]
    candidates = sorted(set(targets))
    selected: list[float] = []
    covered: set[int] = set()
    best_set: list[float] = []
    best_f1 = -1.0

    for _ in range(min(max_candidates, len(candidates))):
        ranked = []
        for candidate in candidates:
            if candidate in selected:
                continue
            newly_covered = sum(
                1 for index, target in enumerate(targets)
                if index not in covered and covers(candidate, target)
            )
            total_covered = sum(
                1 for target in targets
                if any(covers(value, target) for value in selected + [candidate])
            )
            ranked.append((newly_covered, total_covered, -candidate, candidate))
        if not ranked:
            break
        candidate = max(ranked)[-1]
        selected.append(candidate)
        covered = {
            index for index, target in enumerate(targets)
            if any(covers(value, target) for value in selected)
        }
        mean_f1 = (len(covered) / len(targets)) * (2.0 / (len(selected) + 1.0))
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_set = list(selected)
    return best_set


def fit_policy(
    rows: list[dict[str, Any]], *, max_candidates: int, min_type_rows: int
) -> dict[str, list[float]]:
    policy = {"__global__": fit_candidate_set(rows, max_candidates)}
    if min_type_rows <= 0:
        return policy
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[venue_type(row["SubjectEntity"])].append(row)
    for name, group in sorted(grouped.items()):
        if len(group) >= min_type_rows:
            policy[name] = fit_candidate_set(group, max_candidates)
    return policy


def predict(rows: list[dict[str, Any]], policy: dict[str, list[float]]) -> list[dict[str, Any]]:
    predictions = []
    for row in rows:
        values = policy.get(venue_type(row["SubjectEntity"]), policy["__global__"])
        predictions.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": RELATION,
                "ObjectEntities": [format(value, ".12g") for value in values],
            }
        )
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train", type=Path, default=Path("official_release_20260808/train.jsonl")
    )
    parser.add_argument(
        "--validation-input", type=Path, default=Path("official_release_20260808/val.jsonl")
    )
    parser.add_argument(
        "--test-input", type=Path, default=Path("official_release_20260808/test.jsonl")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-candidates", type=int, default=20)
    parser.add_argument("--type-minimums", nargs="*", type=int, default=[0, 8, 12, 20])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = [row for row in read_jsonl(args.train) if row["Relation"] == RELATION]
    strategies = [f"type_min_{value}" for value in args.type_minimums]
    oof_by_strategy: dict[str, dict[tuple[str, str], dict[str, Any]]] = {
        name: {} for name in strategies
    }
    fold_records = []

    for fold in range(args.folds):
        fitting = [row for row in train if stable_fold(row["SubjectEntity"], args.folds) != fold]
        heldout = [row for row in train if stable_fold(row["SubjectEntity"], args.folds) == fold]
        for minimum, strategy in zip(args.type_minimums, strategies, strict=True):
            policy = fit_policy(
                fitting,
                max_candidates=args.max_candidates,
                min_type_rows=minimum,
            )
            predictions = predict(heldout, policy)
            for row in predictions:
                oof_by_strategy[strategy][(row["SubjectEntity"], row["Relation"])] = row
            fold_score = evaluate_matching_predictions(predictions, heldout)[RELATION]
            fold_records.append(
                {
                    "fold": fold,
                    "strategy": strategy,
                    "fit_rows": len(fitting),
                    "heldout_rows": len(heldout),
                    "policy": policy,
                    "heldout_f1": fold_score["macro-f1"],
                }
            )

    results = []
    for minimum, strategy in zip(args.type_minimums, strategies, strict=True):
        oof = [oof_by_strategy[strategy][(row["SubjectEntity"], RELATION)] for row in train]
        oof_path = args.output_dir / f"{strategy}.oof.predictions.jsonl"
        write_jsonl(oof_path, oof)
        score = evaluate_matching_predictions(oof, train)[RELATION]
        deployment_policy = fit_policy(
            train,
            max_candidates=args.max_candidates,
            min_type_rows=minimum,
        )
        val_rows = [row for row in read_jsonl(args.validation_input) if row["Relation"] == RELATION]
        test_rows = [row for row in read_jsonl(args.test_input) if row["Relation"] == RELATION]
        val_path = args.output_dir / f"{strategy}.validation.predictions.jsonl"
        test_path = args.output_dir / f"{strategy}.test.predictions.jsonl"
        write_jsonl(val_path, predict(val_rows, deployment_policy))
        write_jsonl(test_path, predict(test_rows, deployment_policy))
        results.append(
            {
                "strategy": strategy,
                "type_minimum": minimum,
                "oof_f1": score["macro-f1"],
                "oof_precision": score["macro-p"],
                "oof_recall": score["macro-r"],
                "oof_average_predictions": score["avg. #preds"],
                "deployment_policy": deployment_policy,
                "paths": {
                    "oof": str(oof_path),
                    "validation": str(val_path),
                    "test": str(test_path),
                },
                "sha256": {
                    "oof": sha256(oof_path),
                    "validation": sha256(val_path),
                    "test": sha256(test_path),
                },
            }
        )
    results.sort(key=lambda row: (-row["oof_f1"], row["strategy"]))
    report = {
        "method": (
            "Five-fold subject-hash cross-fitting. Greedily select released-train capacity "
            "values that maximize 5%-tolerance coverage, then choose candidate-set size on "
            "fitting rows only. Optional venue-type policies back off to the global set."
        ),
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "folds": args.folds,
        "max_candidates": args.max_candidates,
        "fold_records": fold_records,
        "results": results,
    }
    report_path = args.output_dir / "capacity_candidate_prior_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "results": results}, indent=2))


if __name__ == "__main__":
    main()
