#!/usr/bin/env python3
"""Choose among existing capacity candidates with released-train medians.

This is a diagnostic, not a standalone predictor. It never invents a new
capacity value; for rows with multiple numeric predictions it optionally keeps
the candidate closest to a median derived from released-train venue keys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from capacity_train_priors import build_medians, group_keys, object_value
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def score_macro(summary: dict[str, dict[str, float]]) -> float:
    return summary["*** All Relations ***"]["macro-f1"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate_numbers(row: dict[str, Any]) -> list[tuple[str, float]]:
    values: list[tuple[str, float]] = []
    for obj in canonical_objects(row):
        value = parse_float(obj)
        if value is not None and value > 0:
            values.append((obj, value))
    return values


def log_distance(value: float, median: float) -> float:
    if value <= 0 or median <= 0:
        return float("inf")
    return abs(math.log(value / median))


def row_medians(
    subject: str,
    medians: dict[tuple[str, str], float],
    mode: str,
) -> list[tuple[tuple[str, str], float]]:
    matches = [(key, medians[key]) for key in group_keys(subject) if key in medians]
    if not matches:
        return []
    if mode == "first_key":
        return matches[:1]
    if mode == "median_of_keys":
        return [(("combined", "median_of_keys"), statistics.median([value for _, value in matches]))]
    if mode == "all_keys_best":
        return matches
    raise ValueError(f"Unknown mode: {mode}")


def choose_existing(
    values: list[tuple[str, float]],
    medians_for_row: list[tuple[tuple[str, str], float]],
    margin: float,
) -> tuple[str | None, dict[str, Any]]:
    best: tuple[float, str, float, tuple[str, str]] | None = None
    second_distance = float("inf")
    for key, median in medians_for_row:
        distances = sorted((log_distance(value, median), obj, value, key) for obj, value in values)
        if not distances:
            continue
        row_best = distances[0]
        if len(distances) > 1:
            second_distance = min(second_distance, distances[1][0])
        if best is None or row_best[0] < best[0]:
            best = row_best
    if best is None:
        return None, {"reason": "no_median"}
    confidence = second_distance - best[0]
    if confidence < margin:
        return None, {
            "reason": "below_margin",
            "best_distance": best[0],
            "second_distance": second_distance,
            "confidence": confidence,
        }
    return best[1], {
        "reason": "chosen",
        "chosen_value": best[2],
        "median_key": list(best[3]),
        "best_distance": best[0],
        "second_distance": second_distance,
        "confidence": confidence,
    }


def apply_policy(
    rows: list[dict[str, Any]],
    medians: dict[tuple[str, str], float],
    mode: str,
    margin: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidate_rows: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    for row in rows:
        new_row = dict(row)
        if row.get("Relation") != "hasCapacity":
            candidate_rows.append(new_row)
            continue
        values = candidate_numbers(row)
        old_objects = canonical_objects(row)
        medians_for_row = row_medians(row["SubjectEntity"], medians, mode)
        if len(values) < 2 or not medians_for_row:
            candidate_rows.append(new_row)
            continue
        chosen, meta = choose_existing(values, medians_for_row, margin)
        if chosen is not None and [chosen] != old_objects:
            new_row["ObjectEntities"] = [chosen]
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": old_objects,
                    "new": [chosen],
                    "values": [{"object": obj, "value": value} for obj, value in values],
                    "row_medians": [{"key": list(key), "median": value} for key, value in medians_for_row],
                    **meta,
                }
            )
        candidate_rows.append(new_row)
    return candidate_rows, changes


def synthetic_pair_sanity(
    train_rows: list[dict[str, Any]],
    min_group_size: int,
    mode: str,
) -> dict[str, Any]:
    """Transparent, limited LOO sanity check.

    For each train row, compare the true value against common generic distractor
    capacities. This tests whether the median prior usually prefers the true
    scale when the true value is present, but it is not a substitute for hidden
    validation because the distractors are synthetic.
    """

    rows = [row for row in train_rows if row.get("Relation") == "hasCapacity" and object_value(row) is not None]
    generic_values = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 30000, 50000, 80000, 100000]
    total = 0
    covered = 0
    wins = 0
    ties = 0
    by_subject = []
    for i, row in enumerate(rows):
        total += 1
        other_rows = rows[:i] + rows[i + 1 :]
        medians = build_medians(other_rows, min_group_size)
        medians_for_row = row_medians(row["SubjectEntity"], medians, mode)
        true_value = object_value(row)
        if true_value is None or not medians_for_row:
            continue
        covered += 1
        distractors = [value for value in generic_values if abs(value - true_value) / max(true_value, 1.0) > 0.05]
        true_best_count = 0
        tie_count = 0
        pair_count = 0
        for distractor in distractors:
            pair_count += 1
            values = [(str(int(true_value)), true_value), (str(int(distractor)), float(distractor))]
            chosen, meta = choose_existing(values, medians_for_row, margin=0.0)
            if chosen == str(int(true_value)):
                true_best_count += 1
            elif meta.get("confidence") == 0:
                tie_count += 1
        if pair_count:
            wins += true_best_count
            ties += tie_count
            by_subject.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "true_value": true_value,
                    "pair_count": pair_count,
                    "true_choice_rate": true_best_count / pair_count,
                    "tie_rate": tie_count / pair_count,
                    "row_medians": [{"key": list(key), "median": value} for key, value in medians_for_row],
                }
            )
    pair_total = sum(item["pair_count"] for item in by_subject)
    return {
        "note": "Synthetic leave-one-out sanity only: pair choices include the true train value plus generic distractors.",
        "min_group_size": min_group_size,
        "mode": mode,
        "train_capacity_rows": total,
        "covered_rows": covered,
        "synthetic_pairs": pair_total,
        "true_choice_rate": wins / pair_total if pair_total else 0.0,
        "tie_rate": ties / pair_total if pair_total else 0.0,
        "sample_rows": sorted(by_subject, key=lambda item: item["true_choice_rate"])[:20],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-group-sizes", default="2,3,4,5,8,10,15,20")
    parser.add_argument("--modes", default="first_key,median_of_keys,all_keys_best")
    parser.add_argument("--margins", default="0,0.05,0.1,0.2,0.33,0.5,0.75,1.0")
    parser.add_argument("--write-nonnegative", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    train_rows = read_jsonl(args.train)
    gold_rows = read_jsonl(args.gold)
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    base_macro = score_macro(base_summary)
    min_group_sizes = [int(item) for item in args.min_group_sizes.split(",") if item.strip()]
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    margins = [float(item) for item in args.margins.split(",") if item.strip()]

    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "train": str(args.train),
        "gold": str(args.gold),
        "baseline_macro_f1": base_macro,
        "baseline_capacity": base_summary["hasCapacity"],
        "runs": [],
        "synthetic_pair_sanity": [],
    }

    for min_group_size in min_group_sizes:
        medians = build_medians(train_rows, min_group_size)
        for mode in modes:
            report["synthetic_pair_sanity"].append(synthetic_pair_sanity(train_rows, min_group_size, mode))
            for margin in margins:
                candidate, changes = apply_policy(baseline_rows, medians, mode, margin)
                summary = evaluate_predictions(candidate, gold_rows)
                stem = f"capacity_train_median_choice_mg{min_group_size}_{mode}_margin{margin:g}".replace(".", "p")
                run = {
                    "min_group_size": min_group_size,
                    "mode": mode,
                    "margin": margin,
                    "changed_rows": len(changes),
                    "macro_f1": score_macro(summary),
                    "capacity_f1": summary["hasCapacity"]["macro-f1"],
                    "capacity_p": summary["hasCapacity"]["macro-p"],
                    "capacity_r": summary["hasCapacity"]["macro-r"],
                }
                if len(changes) and (not args.write_nonnegative or run["macro_f1"] >= base_macro):
                    output = args.output_dir / f"{stem}.jsonl"
                    changes_path = args.output_dir / f"{stem}.changes.json"
                    summary_path = args.output_dir / f"{stem}.summary.json"
                    write_jsonl(output, candidate)
                    changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
                    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
                    run.update(
                        {
                            "output": str(output),
                            "output_sha256": sha256(output),
                            "changes": str(changes_path),
                            "changes_sha256": sha256(changes_path),
                            "summary": str(summary_path),
                            "summary_sha256": sha256(summary_path),
                        }
                    )
                report["runs"].append(run)

    report["runs"].sort(
        key=lambda item: (item["macro_f1"], item["capacity_f1"], item["capacity_p"], -item["changed_rows"]),
        reverse=True,
    )
    report_path = args.output_dir / "capacity_train_median_pair_choice_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Baseline macro-F1: {base_macro:.10f}")
    print("macro_f1 capacity_f1 capacity_p capacity_r changed min_group mode margin")
    for run in report["runs"][:40]:
        print(
            f"{run['macro_f1']:.10f} {run['capacity_f1']:.10f} {run['capacity_p']:.10f} "
            f"{run['capacity_r']:.10f} {run['changed_rows']:7d} {run['min_group_size']:9d} "
            f"{run['mode']} {run['margin']:.3g}"
        )
    print(f"Wrote {report_path}")
    print(f"SHA-256: {sha256(report_path)}")


if __name__ == "__main__":
    main()
