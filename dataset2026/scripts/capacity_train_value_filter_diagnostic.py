#!/usr/bin/env python3
"""Diagnose filtering capacity predictions by released-train numeric values."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def train_capacity_values(train_rows: list[dict[str, Any]]) -> list[float]:
    values = []
    for row in train_rows:
        if row.get("Relation") != "hasCapacity":
            continue
        for obj in canonical_objects(row):
            value = parse_float(obj)
            if value is not None:
                values.append(value)
    return sorted(set(values))


def near_train_value(value: float, train_values: list[float], rel_tol: float, abs_tol: float) -> bool:
    for train_value in train_values:
        tolerance = max(abs_tol, abs(train_value) * rel_tol)
        if abs(value - train_value) <= tolerance:
            return True
    return False


def score_macro(summary: dict[str, dict[str, float]]) -> float:
    return summary["*** All Relations ***"]["macro-f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rel-tolerances", default="0,0.01,0.02,0.05,0.10,0.20")
    parser.add_argument("--abs-tolerances", default="0,1,10,100")
    parser.add_argument("--write-nonnegative", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    train_values = train_capacity_values(read_jsonl(args.train))
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    base_macro = score_macro(base_summary)
    rel_tolerances = [float(item) for item in args.rel_tolerances.split(",") if item.strip()]
    abs_tolerances = [float(item) for item in args.abs_tolerances.split(",") if item.strip()]

    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "train": str(args.train),
        "gold": str(args.gold),
        "baseline_macro_f1": base_macro,
        "baseline_capacity": base_summary["hasCapacity"],
        "train_capacity_value_count": len(train_values),
        "runs": [],
    }

    for rel_tol in rel_tolerances:
        for abs_tol in abs_tolerances:
            candidate = []
            changes = []
            for row in baseline_rows:
                new_row = dict(row)
                if row.get("Relation") == "hasCapacity":
                    old_objects = canonical_objects(row)
                    new_objects = []
                    for obj in old_objects:
                        value = parse_float(obj)
                        if value is not None and near_train_value(value, train_values, rel_tol, abs_tol):
                            new_objects.append(obj)
                    if new_objects != old_objects:
                        changes.append(
                            {
                                "SubjectEntity": row["SubjectEntity"],
                                "old": old_objects,
                                "new": new_objects,
                            }
                        )
                    new_row["ObjectEntities"] = new_objects
                candidate.append(new_row)

            summary = evaluate_predictions(candidate, gold_rows)
            stem = f"capacity_train_value_filter_reltol{rel_tol:g}_abstol{abs_tol:g}".replace(".", "p")
            run = {
                "rel_tol": rel_tol,
                "abs_tol": abs_tol,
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
                changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n")
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
                run.update(
                    {
                        "output": str(output),
                        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                        "changes": str(changes_path),
                        "changes_sha256": hashlib.sha256(changes_path.read_bytes()).hexdigest(),
                        "summary": str(summary_path),
                        "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                    }
                )
            report["runs"].append(run)

    report["runs"].sort(key=lambda item: (item["macro_f1"], item["capacity_f1"], item["capacity_p"]), reverse=True)
    report_path = args.output_dir / "capacity_train_value_filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Baseline macro-F1: {base_macro:.10f}")
    print("macro_f1 capacity_f1 capacity_p capacity_r changed rel_tol abs_tol")
    for run in report["runs"][:30]:
        print(
            f"{run['macro_f1']:.10f} {run['capacity_f1']:.10f} {run['capacity_p']:.10f} "
            f"{run['capacity_r']:.10f} {run['changed_rows']:7d} {run['rel_tol']:.3g} {run['abs_tol']:.3g}"
        )
    print(f"Wrote {report_path}")
    print(f"SHA-256: {hashlib.sha256(report_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
