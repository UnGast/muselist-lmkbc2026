#!/usr/bin/env python3
"""Diagnose cross-award frequent-name pruning for award predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from lmkbc_utils import evaluate_predictions, normalize_string, prediction_row, read_jsonl, write_jsonl


def award_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["Relation"] == "awardWonBy"]


def frequency(rows: list[dict], exclude_subject: str | None = None) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in award_rows(rows):
        if row["SubjectEntity"] == exclude_subject:
            continue
        for value in {normalize_string(str(item)) for item in row.get("ObjectEntities", [])}:
            if value:
                counts[value] += 1
    return counts


def prune(rows: list[dict], threshold: int, leave_one_subject: str | None = None) -> tuple[list[dict], list[dict]]:
    counts = frequency(rows, exclude_subject=leave_one_subject)
    output = []
    changes = []
    for row in rows:
        objects = [str(item) for item in row.get("ObjectEntities", [])]
        if row["Relation"] == "awardWonBy":
            kept = [value for value in objects if counts[normalize_string(value)] < threshold]
            dropped = [value for value in objects if counts[normalize_string(value)] >= threshold]
            if dropped:
                changes.append(
                    {
                        "SubjectEntity": row["SubjectEntity"],
                        "dropped_count": len(dropped),
                        "dropped": dropped,
                    }
                )
            objects = kept
        output.append(prediction_row(row, objects))
    return output, changes


def score(candidate: list[dict], gold: list[dict]) -> dict:
    summary = evaluate_predictions(candidate, gold)
    return {
        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
        "award_f1": summary["awardWonBy"]["macro-f1"],
        "award_p": summary["awardWonBy"]["macro-p"],
        "award_r": summary["awardWonBy"]["macro-r"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--thresholds", default="2,3,4,5,6,7,8,9,10")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--write-best", action="store_true")
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold = read_jsonl(args.gold)
    thresholds = [int(item) for item in args.thresholds.split(",") if item.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_score = score(rows, gold)
    report = {
        "input": str(args.predictions),
        "input_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "base": base_score,
        "thresholds": [],
    }
    best_item = None
    for threshold in thresholds:
        candidate, changes = prune(rows, threshold)
        full_score = score(candidate, gold)
        loo_scores = []
        for award_row in award_rows(rows):
            loo_candidate, _ = prune(rows, threshold, leave_one_subject=award_row["SubjectEntity"])
            loo_scores.append(
                {
                    "SubjectEntity": award_row["SubjectEntity"],
                    **score(loo_candidate, gold),
                }
            )
        item = {
            "threshold": threshold,
            "full": full_score,
            "changed_rows": len(changes),
            "dropped_values": sum(change["dropped_count"] for change in changes),
            "leave_one_macro_min": min(row["macro_f1"] for row in loo_scores),
            "leave_one_macro_mean": sum(row["macro_f1"] for row in loo_scores) / len(loo_scores),
            "leave_one_award_min": min(row["award_f1"] for row in loo_scores),
            "leave_one_award_mean": sum(row["award_f1"] for row in loo_scores) / len(loo_scores),
            "changes": changes,
        }
        report["thresholds"].append(item)
        if best_item is None or full_score["macro_f1"] > best_item["full"]["macro_f1"]:
            best_item = item
        if args.write_best and full_score["macro_f1"] >= base_score["macro_f1"]:
            output = args.output_dir / f"award_frequency_prune_ge{threshold}.jsonl"
            changes_path = args.output_dir / f"award_frequency_prune_ge{threshold}.changes.json"
            write_jsonl(output, candidate)
            changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n")
            item["output"] = str(output)
            item["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
            item["changes_path"] = str(changes_path)
            item["changes_sha256"] = hashlib.sha256(changes_path.read_bytes()).hexdigest()

    report_path = args.output_dir / "award_frequency_prune_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Base macro-F1: {base_score['macro_f1']:.10f} award-F1: {base_score['award_f1']:.10f}")
    print("threshold macro_f1 award_f1 award_p award_r changed dropped loo_macro_mean loo_award_mean")
    for item in report["thresholds"]:
        full = item["full"]
        print(
            f"{item['threshold']} {full['macro_f1']:.10f} {full['award_f1']:.10f} "
            f"{full['award_p']:.4f} {full['award_r']:.4f} {item['changed_rows']} "
            f"{item['dropped_values']} {item['leave_one_macro_mean']:.10f} {item['leave_one_award_mean']:.10f}"
        )
    print(f"Wrote {report_path}")
    print(f"SHA-256: {hashlib.sha256(report_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
