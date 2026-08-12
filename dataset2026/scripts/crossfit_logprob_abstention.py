#!/usr/bin/env python3
"""Evaluate answer-token log-probability abstention on released labels."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, parse_object_list, prediction_row, read_jsonl


FEATURES = (
    "answer_mean_logprob",
    "answer_min_logprob",
    "answer_first_logprob",
    "answer_mean_margin",
    "answer_min_margin",
)


def token_text(item: dict[str, Any]) -> str:
    raw_bytes = item.get("bytes")
    if isinstance(raw_bytes, list):
        try:
            return bytes(raw_bytes).decode("utf-8")
        except (UnicodeDecodeError, ValueError):
            pass
    return str(item.get("token", ""))


def token_margin(item: dict[str, Any]) -> float:
    chosen = float(item["logprob"])
    alternatives = [
        float(candidate["logprob"])
        for candidate in item.get("top_logprobs", [])
        if token_text(candidate) != token_text(item)
    ]
    return chosen - max(alternatives) if alternatives else math.nan


def answer_token_features(row: dict[str, Any], answers: list[str]) -> dict[str, float] | None:
    content = row.get("logprobs", {}).get("content", [])
    if not content or not answers:
        return None
    pieces = [token_text(item) for item in content]
    rendered = "".join(pieces)
    offsets = []
    cursor = 0
    for piece in pieces:
        offsets.append((cursor, cursor + len(piece)))
        cursor += len(piece)

    selected: list[int] = []
    search_from = 0
    for answer in answers:
        start = rendered.find(answer, search_from)
        if start < 0:
            start = rendered.find(answer)
        if start < 0:
            return None
        end = start + len(answer)
        selected.extend(index for index, (left, right) in enumerate(offsets) if right > start and left < end)
        search_from = end
    selected = sorted(set(selected))
    if not selected:
        return None

    logprobs = [float(content[index]["logprob"]) for index in selected]
    margins = [token_margin(content[index]) for index in selected]
    finite_margins = [value for value in margins if math.isfinite(value)]
    return {
        "answer_mean_logprob": mean(logprobs),
        "answer_min_logprob": min(logprobs),
        "answer_first_logprob": logprobs[0],
        "answer_mean_margin": mean(finite_margins) if finite_margins else math.nan,
        "answer_min_margin": min(finite_margins) if finite_margins else math.nan,
    }


def score(rows: list[dict[str, Any]], gold: list[dict[str, Any]], feature: str, threshold: float) -> float:
    predictions = []
    for row in rows:
        answers = row["answers"]
        confidence = row["features"].get(feature, math.nan) if row["features"] else math.nan
        kept = answers if not answers or (math.isfinite(confidence) and confidence >= threshold) else []
        predictions.append(prediction_row(row, kept))
    summary = evaluate_matching_predictions(predictions, gold)
    return float(summary[rows[0]["Relation"]]["macro-f1"])


def thresholds(rows: list[dict[str, Any]], feature: str) -> list[float]:
    values = sorted({
        row["features"][feature]
        for row in rows
        if row["answers"] and row["features"] and math.isfinite(row["features"][feature])
    })
    if not values:
        return [-math.inf]
    return [-math.inf, *[(left + right) / 2 for left, right in zip(values, values[1:])], math.inf]


def select_threshold(rows: list[dict[str, Any]], gold: list[dict[str, Any]], feature: str) -> tuple[float, float]:
    candidates = [(score(rows, gold, feature, threshold), threshold) for threshold in thresholds(rows, feature)]
    best_score = max(item[0] for item in candidates)
    best_threshold = min(item[1] for item in candidates if item[0] == best_score)
    return best_threshold, best_score


def report_threshold(value: float) -> float | str:
    if value == math.inf:
        return "inf"
    if value == -math.inf:
        return "-inf"
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    source_rows = read_jsonl(args.responses)
    gold = read_jsonl(args.gold)
    rows = []
    missing_logprobs = 0
    unaligned_answers = 0
    for index, source in enumerate(source_rows):
        answers = parse_object_list(source.get("raw", ""))
        features = answer_token_features(source, answers)
        if source.get("logprobs") is None:
            missing_logprobs += 1
        elif answers and features is None:
            unaligned_answers += 1
        rows.append({
            "index": index,
            "SubjectEntity": source["SubjectEntity"],
            "Relation": source["Relation"],
            "answers": answers,
            "features": features,
        })
    if not rows:
        raise SystemExit("No response rows found.")
    relations = {row["Relation"] for row in rows}
    if len(relations) != 1:
        raise SystemExit("Analyze one relation at a time.")

    baseline = score(rows, gold, FEATURES[0], -math.inf)
    feature_reports = {}
    for feature in FEATURES:
        selected_threshold, selected_score = select_threshold(rows, gold, feature)
        held_out_scores = []
        fold_thresholds = []
        for fold in range(args.folds):
            train_rows = [row for row in rows if row["index"] % args.folds != fold]
            held_out_rows = [row for row in rows if row["index"] % args.folds == fold]
            threshold, train_score = select_threshold(train_rows, gold, feature)
            held_out_scores.append(score(held_out_rows, gold, feature, threshold))
            fold_thresholds.append({
                "fold": fold,
                "threshold": report_threshold(threshold),
                "train_macro_f1": train_score,
                "held_out_macro_f1": held_out_scores[-1],
                "held_out_rows": len(held_out_rows),
            })
        crossfit = sum(
            item["held_out_macro_f1"] * item["held_out_rows"] for item in fold_thresholds
        ) / len(rows)
        feature_reports[feature] = {
            "selected_threshold_full_train": report_threshold(selected_threshold),
            "optimized_full_train_macro_f1": selected_score,
            "crossfit_macro_f1": crossfit,
            "folds": fold_thresholds,
        }

    report = {
        "responses": str(args.responses),
        "gold": str(args.gold),
        "relation": rows[0]["Relation"],
        "rows": len(rows),
        "missing_logprobs": missing_logprobs,
        "unaligned_nonempty_answers": unaligned_answers,
        "direct_macro_f1": baseline,
        "features": feature_reports,
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
