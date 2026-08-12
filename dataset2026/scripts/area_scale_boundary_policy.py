#!/usr/bin/env python3
"""Train-calibrate and apply boundary-aware area-scale bracket pruning."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    parse_float,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


RANGES: dict[str, tuple[float, float]] = {
    "under_0p01": (float("-inf"), 0.01),
    "0p01_to_0p1": (0.01, 0.1),
    "0p1_to_1": (0.1, 1.0),
    "1_to_10": (1.0, 10.0),
    "10_to_50": (10.0, 50.0),
    "50_to_200": (50.0, 200.0),
    "200_to_500": (200.0, 500.0),
    "500_to_1000": (500.0, 1000.0),
    "1000_to_5000": (1000.0, 5000.0),
    "5000_plus": (5000.0, float("inf")),
}
ORDER = list(RANGES)
KNOWN = set(RANGES)
ALL = KNOWN | {"unknown"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def bracket_for_number(value: float) -> str | None:
    for name, (lo, hi) in RANGES.items():
        if lo <= value < hi:
            return name
    return None


def expanded_value_brackets(value: float, boundary_ratio: float) -> set[str]:
    own = bracket_for_number(value)
    if own is None:
        return set()
    out = {own}
    idx = ORDER.index(own)
    lo, hi = RANGES[own]
    if idx > 0 and lo > 0 and value <= lo * (1.0 + boundary_ratio):
        out.add(ORDER[idx - 1])
    if idx + 1 < len(ORDER) and hi < float("inf") and value >= hi * (1.0 - boundary_ratio):
        out.add(ORDER[idx + 1])
    return out


def parsed_brackets(row: dict[str, Any]) -> list[str]:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(raw_content(row))
    out = []
    for value in parsed:
        text = str(value).strip()
        if text in ALL:
            out.append(text)
    return out or ["unknown"]


def vote_counts(responses: Path) -> dict[tuple[str, str], Counter[str]]:
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in read_jsonl(responses):
        for bracket in parsed_brackets(row):
            counts[key(row)][bracket] += 1
    return counts


def allowed_brackets(counts: Counter[str], mode: str, min_votes: int) -> set[str]:
    known_counts = {name: count for name, count in counts.items() if name in KNOWN and count >= min_votes}
    if not known_counts:
        return set()
    if mode == "voted":
        return set(known_counts)
    if mode == "top":
        max_count = max(known_counts.values())
        return {name for name, count in known_counts.items() if count == max_count}
    raise ValueError(mode)


def score_bracket_policy(
    gold_rows: list[dict[str, Any]],
    counts_by_key: dict[tuple[str, str], Counter[str]],
    mode: str,
    min_votes: int,
    boundary_ratio: float,
) -> dict[str, Any]:
    rows = covered = correct = empty_gold = 0
    examples = []
    for row in gold_rows:
        if row.get("Relation") != "hasArea":
            continue
        rows += 1
        gold_values = [parse_float(obj) for obj in canonical_objects(row)]
        gold_values = [value for value in gold_values if value is not None]
        if not gold_values:
            empty_gold += 1
            continue
        allowed = allowed_brackets(counts_by_key.get(key(row), Counter()), mode, min_votes)
        if not allowed:
            continue
        covered += 1
        hit = any(expanded_value_brackets(value, boundary_ratio) & allowed for value in gold_values)
        if hit:
            correct += 1
        elif len(examples) < 20:
            examples.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "gold_values": gold_values,
                    "gold_boundary_brackets": sorted(
                        {b for value in gold_values for b in expanded_value_brackets(value, boundary_ratio)}
                    ),
                    "allowed_brackets": sorted(allowed),
                    "votes": dict(counts_by_key.get(key(row), Counter())),
                }
            )
    denom = rows - empty_gold
    precision = correct / covered if covered else 0.0
    recall = correct / denom if denom else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "mode": mode,
        "min_votes": min_votes,
        "boundary_ratio": boundary_ratio,
        "rows": rows,
        "empty_gold": empty_gold,
        "covered_gold_rows": covered,
        "correct_gold_boundary_covered": correct,
        "incorrect_gold_boundary_covered": covered - correct,
        "precision_when_nonempty": precision,
        "recall": recall,
        "f1": f1,
        "incorrect_examples": examples,
    }


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    counts_by_key: dict[tuple[str, str], Counter[str]],
    mode: str,
    min_votes: int,
    boundary_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = []
    changes = []
    for row in baseline_rows:
        if row.get("Relation") != "hasArea":
            out.append(row)
            continue
        allowed = allowed_brackets(counts_by_key.get(key(row), Counter()), mode, min_votes)
        old_objects = canonical_objects(row)
        new_objects = old_objects
        if allowed:
            kept = []
            for obj in old_objects:
                value = parse_float(obj)
                if value is None:
                    kept.append(obj)
                    continue
                if expanded_value_brackets(value, boundary_ratio) & allowed:
                    kept.append(obj)
            if kept:
                new_objects = kept
        if new_objects != old_objects:
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "old": old_objects,
                    "new": new_objects,
                    "allowed_brackets": sorted(allowed),
                    "votes": dict(counts_by_key.get(key(row), Counter())),
                }
            )
            row = dict(row)
            row["ObjectEntities"] = [[value] for value in new_objects]
        out.append(row)
    return out, changes


def safe_float_label(value: float) -> str:
    text = ("%g" % value).replace("-", "neg").replace(".", "p")
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-responses", type=Path, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-responses", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_counts = vote_counts(args.train_responses)
    val_counts = vote_counts(args.val_responses)
    train_rows = read_jsonl(args.train_gold)
    baseline_rows = read_jsonl(args.baseline)
    val_gold_rows = read_jsonl(args.val_gold)
    baseline_summary = evaluate_predictions(baseline_rows, val_gold_rows)

    grid = [
        (mode, min_votes, boundary_ratio)
        for mode in ("top", "voted")
        for min_votes in (1, 2, 3)
        for boundary_ratio in (0.0, 0.02, 0.05, 0.10, 0.20)
    ]
    train_scores = [
        score_bracket_policy(train_rows, train_counts, mode, min_votes, boundary_ratio)
        for mode, min_votes, boundary_ratio in grid
    ]
    selected = max(
        train_scores,
        key=lambda row: (
            row["f1"],
            row["precision_when_nonempty"],
            row["recall"],
            -row["boundary_ratio"],
            row["min_votes"],
        ),
    )
    val_runs = []
    for mode, min_votes, boundary_ratio in grid:
        candidate_rows, changes = apply_policy(baseline_rows, val_counts, mode, min_votes, boundary_ratio)
        suffix = f"{mode}_min{min_votes}_br{safe_float_label(boundary_ratio)}"
        out_path = args.output_dir / f"area_scale_boundary_{suffix}.jsonl"
        changes_path = args.output_dir / f"area_scale_boundary_{suffix}.changes.json"
        summary_path = args.output_dir / f"area_scale_boundary_{suffix}.summary.json"
        write_jsonl(out_path, candidate_rows)
        changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        summary = evaluate_predictions(candidate_rows, val_gold_rows)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        val_runs.append(
            {
                "mode": mode,
                "min_votes": min_votes,
                "boundary_ratio": boundary_ratio,
                "changed_rows": len(changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "area_f1": summary["hasArea"]["macro-f1"],
                "area_p": summary["hasArea"]["macro-p"],
                "area_r": summary["hasArea"]["macro-r"],
                "output": str(out_path),
                "output_sha256": sha256(out_path),
                "changes": str(changes_path),
                "changes_sha256": sha256(changes_path),
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
            }
        )
    val_runs.sort(key=lambda row: (row["macro_f1"], row["area_f1"], -row["changed_rows"]), reverse=True)
    selected_val = [
        row
        for row in val_runs
        if row["mode"] == selected["mode"]
        and row["min_votes"] == selected["min_votes"]
        and row["boundary_ratio"] == selected["boundary_ratio"]
    ][0]
    report = {
        "goal": "train-calibrate boundary-aware area-scale bracket pruning",
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_area": baseline_summary["hasArea"],
        "train_responses": str(args.train_responses),
        "train_responses_sha256": sha256(args.train_responses),
        "val_responses": str(args.val_responses),
        "val_responses_sha256": sha256(args.val_responses),
        "selection_rule": "Choose train policy with highest bracket-boundary F1, then precision, recall; ties prefer narrower boundary ratio and higher min_votes.",
        "train_policy_scores": train_scores,
        "selected_train_policy": selected,
        "selected_validation_run": selected_val,
        "top_validation_runs": val_runs[:10],
        "decision_hint": "promote only if selected validation run improves and changed-row/boundary behavior is plausible",
    }
    report_path = args.output_dir / "area_scale_boundary_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "selected_validation_run": selected_val}, indent=2))


if __name__ == "__main__":
    main()
