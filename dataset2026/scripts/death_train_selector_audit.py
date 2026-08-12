#!/usr/bin/env python3
"""Audit train-only selectors for saved death-city fallback candidates.

The input reports are produced by ``train_gated_death_artifact_filter.py``.
This script does not create a new prediction artifact. It compares simple
train-only selector rules against the already-computed validation outcomes so
that validation-positive probes are not mistaken for train-justified methods.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path("runs/api_smoke/scads_20260630_rank1_death_train_gated_artifact_filter")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_runs(root: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for report_path in sorted(root.glob("*/train_gated_death_artifact_filter_report.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        selected = report.get("selected")
        validation = report.get("validation")
        if not selected or not validation:
            continue
        runs.append(
            {
                "run": report_path.parent.name,
                "report": str(report_path),
                "report_sha256": sha256(report_path),
                "train": {
                    "f1": selected["f1"],
                    "precision": selected["precision"],
                    "recall": selected["recall"],
                    "nonempty_rows": selected["nonempty_rows"],
                    "empty_predictions": selected["empty_predictions"],
                    "filter_changed_rows": selected["filter_changed_rows"],
                    "setting": selected["setting"],
                },
                "validation": {
                    "macro_f1": validation["macro_f1"],
                    "death_f1": validation["death_f1"],
                    "death_p": validation["death_p"],
                    "death_r": validation["death_r"],
                    "merge_changed_rows": validation["merge_changed_rows"],
                    "candidate": validation["candidate"],
                    "candidate_sha256": validation["candidate_sha256"],
                    "summary": validation["summary"],
                    "summary_sha256": validation["summary_sha256"],
                    "changes": validation["changes"],
                    "changes_sha256": validation["changes_sha256"],
                },
            }
        )
    return runs


def choose(runs: list[dict[str, Any]], selector: str) -> dict[str, Any]:
    if selector == "train_f1_first":
        key = lambda row: (
            row["train"]["f1"],
            row["train"]["precision"],
            row["train"]["recall"],
            row["train"]["nonempty_rows"],
            row["run"],
        )
    elif selector == "train_precision_first":
        key = lambda row: (
            row["train"]["precision"],
            row["train"]["f1"],
            row["train"]["recall"],
            row["train"]["nonempty_rows"],
            row["run"],
        )
    elif selector == "train_precision_then_sparse":
        key = lambda row: (
            row["train"]["precision"],
            row["train"]["f1"],
            -row["train"]["nonempty_rows"],
            row["train"]["recall"],
            row["run"],
        )
    elif selector == "train_f1_with_precision_0p98":
        eligible = [row for row in runs if row["train"]["precision"] >= 0.98]
        return max(
            eligible,
            key=lambda row: (
                row["train"]["f1"],
                row["train"]["precision"],
                row["train"]["recall"],
                row["train"]["nonempty_rows"],
                row["run"],
            ),
        )
    elif selector == "train_f1_with_precision_0p99":
        eligible = [row for row in runs if row["train"]["precision"] >= 0.99]
        return max(
            eligible,
            key=lambda row: (
                row["train"]["f1"],
                row["train"]["precision"],
                row["train"]["recall"],
                row["train"]["nonempty_rows"],
                row["run"],
            ),
        )
    else:
        raise ValueError(selector)
    return max(runs, key=key)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--baseline-macro-f1", type=float, default=0.6231367957556322)
    parser.add_argument("--baseline-death-f1", type=float, default=0.52)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/api_smoke/scads_20260704_death_train_selector_audit/death_train_selector_audit_report.json"),
    )
    args = parser.parse_args()

    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"No train-gated death reports found under {args.root}")

    selectors = [
        "train_f1_first",
        "train_precision_first",
        "train_precision_then_sparse",
        "train_f1_with_precision_0p98",
        "train_f1_with_precision_0p99",
    ]
    selected = []
    for selector in selectors:
        item = choose(runs, selector)
        selected.append(
            {
                "selector": selector,
                **item,
                "delta_macro_f1": item["validation"]["macro_f1"] - args.baseline_macro_f1,
                "delta_death_f1": item["validation"]["death_f1"] - args.baseline_death_f1,
            }
        )

    validation_top = max(
        runs,
        key=lambda row: (
            row["validation"]["macro_f1"],
            row["validation"]["death_f1"],
            row["train"]["f1"],
            row["train"]["precision"],
            row["run"],
        ),
    )

    report = {
        "goal": "audit whether simple train-only death-city selectors justify the validation-positive final-location min3 probe",
        "root": str(args.root),
        "baseline_macro_f1": args.baseline_macro_f1,
        "baseline_death_f1": args.baseline_death_f1,
        "run_count": len(runs),
        "selectors": selected,
        "validation_top_probe": {
            **validation_top,
            "delta_macro_f1": validation_top["validation"]["macro_f1"] - args.baseline_macro_f1,
            "delta_death_f1": validation_top["validation"]["death_f1"] - args.baseline_death_f1,
        },
        "all_runs_by_train_precision": sorted(
            runs,
            key=lambda row: (
                row["train"]["precision"],
                row["train"]["f1"],
                row["train"]["recall"],
                row["train"]["nonempty_rows"],
                row["run"],
            ),
            reverse=True,
        ),
        "decision": (
            "rejected/no promotion: the validation-top final-location min3 probe is not selected by "
            "the checked train-only selector rules; precision-first rules select negative validation "
            "candidates, and F1-first selects the already-known negative place-recall candidate."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output)}, indent=2))


if __name__ == "__main__":
    main()
