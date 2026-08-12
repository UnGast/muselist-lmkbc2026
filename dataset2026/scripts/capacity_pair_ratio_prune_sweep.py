#!/usr/bin/env python3
"""Sweep label-free pruning rules for two-value capacity rows by value ratio."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_pair(values: list[str]) -> tuple[float, float] | None:
    if len(values) != 2:
        return None
    parsed = [parse_float(value) for value in values]
    if any(value is None or value <= 0 for value in parsed):
        return None
    a, b = parsed  # type: ignore[misc]
    return float(a), float(b)


def ratio_matches(values: list[str], target: float, tolerance: float) -> bool:
    pair = numeric_pair(values)
    if pair is None:
        return False
    low, high = min(pair), max(pair)
    return abs((high / low) - target) <= tolerance


def keep_min(values: list[str]) -> list[str]:
    pair = numeric_pair(values)
    if pair is None:
        return values
    parsed = [(value, parse_float(value)) for value in values]
    return [min(parsed, key=lambda item: item[1] if item[1] is not None else float("inf"))[0]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--targets", type=float, nargs="+", default=[1.25, 2.0, 2.5, 4.0, 5.97])
    parser.add_argument("--tolerances", type=float, nargs="+", default=[0.001, 0.01, 0.03, 0.05])
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)
    runs: list[dict[str, Any]] = []

    target_sets: list[tuple[str, list[float]]] = []
    for target in args.targets:
        target_sets.append((f"ratio_{str(target).replace('.', 'p')}", [target]))
    for i, left in enumerate(args.targets):
        for right in args.targets[i + 1 :]:
            target_sets.append((f"ratio_{str(left).replace('.', 'p')}_{str(right).replace('.', 'p')}", [left, right]))
    target_sets.append(("ratio_all_targets", list(args.targets)))

    for name, targets in target_sets:
        for tolerance in args.tolerances:
            rows = copy.deepcopy(baseline_rows)
            changes = []
            for row in rows:
                if row.get("Relation") != "hasCapacity":
                    continue
                old = canonical_objects(row)
                if not any(ratio_matches(old, target, tolerance) for target in targets):
                    continue
                new = keep_min(old)
                if new == old:
                    continue
                row["ObjectEntities"] = new
                changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "new": new})
            stem = f"{name}_tol{str(tolerance).replace('.', 'p')}_keep_min"
            candidate = args.output_dir / f"{stem}.jsonl"
            summary_path = args.output_dir / f"{stem}.summary.json"
            changes_path = args.output_dir / f"{stem}.changes.json"
            write_jsonl(candidate, rows)
            summary = evaluate_predictions(rows, gold_rows)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            runs.append(
                {
                    "name": stem,
                    "targets": targets,
                    "tolerance": tolerance,
                    "changed_rows": len(changes),
                    "candidate": str(candidate),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "hasCapacity_f1": summary["hasCapacity"]["macro-f1"],
                    "hasCapacity_p": summary["hasCapacity"]["macro-p"],
                    "hasCapacity_r": summary["hasCapacity"]["macro-r"],
                    "sha256": {
                        "candidate": sha256(candidate),
                        "summary": sha256(summary_path),
                        "changes": sha256(changes_path),
                    },
                }
            )

    runs.sort(key=lambda run: (run["macro_f1"], run["hasCapacity_f1"]), reverse=True)
    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_hasCapacity_f1": baseline_summary["hasCapacity"]["macro-f1"],
        "hypothesis": "Some repeated two-value capacity pairs are deterministic model artifacts; keeping the smaller value only for fixed value ratios may improve precision with less churn than pruning every pair.",
        "runs": runs,
    }
    report_path = args.output_dir / "capacity_pair_ratio_prune_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": runs[:10]}, indent=2))


if __name__ == "__main__":
    main()
