#!/usr/bin/env python3
"""Cross-fit a probabilistic decoder for saved numeric anchor comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, parse_float, prediction_row, read_jsonl, write_jsonl


CHOICES = ("target_smaller", "approximately_equal", "target_larger")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_choice(row: dict[str, Any]) -> str | None:
    match = re.search(r"\{.*?\}", raw_content(row), re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    choice = str(value.get("choice", ""))
    return choice if choice in CHOICES else None


def ratio_bin(candidate: float, anchor: float, width: float) -> int:
    raw = math.log2(candidate / anchor) / width
    return max(-12, min(12, math.floor(raw)))


def train_confusion(
    subjects: list[str],
    observations: dict[str, list[tuple[float, str]]],
    gold: dict[str, float],
    width: float,
) -> dict[int, Counter[str]]:
    counts: dict[int, Counter[str]] = defaultdict(Counter)
    for subject in subjects:
        for anchor, choice in observations[subject]:
            counts[ratio_bin(gold[subject], anchor, width)][choice] += 1
    return counts


def rank_values(
    candidates: list[float],
    observations: list[tuple[float, str]],
    confusion: dict[int, Counter[str]],
    width: float,
    smoothing: float,
) -> list[float]:
    scored = []
    global_counts = Counter(choice for counts in confusion.values() for choice, count in counts.items() for _ in range(count))
    for candidate in candidates:
        score = 0.0
        for anchor, choice in observations:
            counts = confusion.get(ratio_bin(candidate, anchor, width), Counter())
            total = sum(counts.values())
            if total:
                probability = (counts[choice] + smoothing) / (total + smoothing * len(CHOICES))
            else:
                probability = (global_counts[choice] + smoothing) / (sum(global_counts.values()) + smoothing * len(CHOICES))
            score += math.log(probability)
        scored.append((score, candidate))
    return [candidate for _, candidate in sorted(scored, key=lambda item: (-item[0], item[1]))]


def render(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:.8g}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--relation", default="hasCapacity")
    parser.add_argument("--target-offset", type=int, default=0)
    parser.add_argument("--target-limit", type=int, default=20)
    parser.add_argument("--vocabulary-offset", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    relation_rows = [row for row in read_jsonl(args.train) if row["Relation"] == args.relation]
    target_rows = relation_rows[args.target_offset : args.target_offset + args.target_limit]
    gold = {row["SubjectEntity"]: parse_float(canonical_objects(row)[0]) for row in target_rows}
    if any(value is None or value <= 0 for value in gold.values()):
        raise SystemExit("Targets require one positive numeric gold value")
    vocabulary = sorted({
        value
        for row in relation_rows[args.vocabulary_offset :]
        for raw in canonical_objects(row)[:1]
        if (value := parse_float(raw)) is not None and value > 0
    })
    observations: dict[str, list[tuple[float, str]]] = defaultdict(list)
    parse_errors = []
    for row in read_jsonl(args.responses):
        choice = parse_choice(row)
        if choice is None:
            parse_errors.append(row.get("request_id"))
            continue
        observations[row["SubjectEntity"]].append((float(row["anchor_value"]), choice))

    subjects = [row["SubjectEntity"] for row in target_rows]
    grid = []
    predictions_by_setting = {}
    for width in (0.25, 0.5, 0.75, 1.0, 1.5):
        for smoothing in (0.1, 0.5, 1.0, 2.0, 5.0):
            ranked_by_subject = {}
            for held_out in subjects:
                confusion = train_confusion([subject for subject in subjects if subject != held_out], observations, gold, width)
                ranked_by_subject[held_out] = rank_values(vocabulary, observations[held_out], confusion, width, smoothing)
            for top_k in (1, 2, 3, 5):
                predictions = [
                    prediction_row(row, [render(value) for value in ranked_by_subject[row["SubjectEntity"]][:top_k]])
                    for row in target_rows
                ]
                summary = evaluate_matching_predictions(predictions, target_rows)[args.relation]
                setting = {"bin_width": width, "smoothing": smoothing, "top_k": top_k}
                grid.append({**setting, "macro_f1": summary["macro-f1"], "macro_p": summary["macro-p"], "macro_r": summary["macro-r"]})
                predictions_by_setting[(width, smoothing, top_k)] = predictions
    grid.sort(key=lambda row: (row["macro_f1"], row["macro_p"], -row["top_k"]), reverse=True)
    selected = grid[0]
    selected_predictions = predictions_by_setting[(selected["bin_width"], selected["smoothing"], selected["top_k"])]
    coverage = sum(float(gold[subject]) in vocabulary for subject in subjects)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "crossfit.predictions.jsonl"
    write_jsonl(output, selected_predictions)
    report = {
        "purpose": "Leave-one-target-out probabilistic decoding of saved same-model anchor comparisons into a later-train exact-value vocabulary.",
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "target_offset": args.target_offset,
        "target_limit": args.target_limit,
        "vocabulary_offset": args.vocabulary_offset,
        "vocabulary_size": len(vocabulary),
        "gold_coverage": coverage,
        "parse_errors": parse_errors,
        "selected": selected,
        "grid": grid,
        "predictions": str(output),
        "predictions_sha256": sha256(output),
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "vocabulary_size": len(vocabulary), "gold_coverage": coverage, "selected": selected}, indent=2))


if __name__ == "__main__":
    main()
