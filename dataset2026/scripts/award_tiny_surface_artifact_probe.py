#!/usr/bin/env python3
"""Tiny deterministic award surface-artifact cleanup probe.

This probe removes only obvious surface artifacts from existing award
predictions: all-lowercase recipient fragments and parenthetical country
suffixes such as ``Name (Canada)``. It does not add, replace, or look up any
facts. Validation labels are used only to score the frozen deletion policies.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


RELATION = "awardWonBy"
POLICIES: dict[str, Callable[[str], bool]] = {
    "drop_lowercase_award_objects": lambda value: value.islower(),
    "drop_parenthetical_country_award_objects": lambda value: bool(
        re.search(r"\([A-Z][A-Za-z .'-]+\)$", value)
    ),
    "drop_lowercase_or_parenthetical_country_award_objects": lambda value: value.islower()
    or bool(re.search(r"\([A-Z][A-Za-z .'-]+\)$", value)),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_policy(
    rows0: list[dict[str, Any]],
    policy_name: str,
    should_drop: Callable[[str], bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(rows0)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row["Relation"] != RELATION:
            continue
        old_objects = [str(obj) for obj in row.get("ObjectEntities", [])]
        new_objects = [obj for obj in old_objects if not should_drop(obj)]
        if new_objects == old_objects:
            continue
        row["ObjectEntities"] = new_objects
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "policy": policy_name,
                "old": old_objects,
                "new": new_objects,
                "dropped": [obj for obj in old_objects if should_drop(obj)],
            }
        )
    return rows, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_summary = evaluate_matching_predictions(rows, gold)
    baseline_macro = baseline_summary["*** All Relations ***"]["macro-f1"]
    results = []
    for name, predicate in POLICIES.items():
        candidate, changes = apply_policy(rows, name, predicate)
        summary = evaluate_matching_predictions(candidate, gold)
        pred_path = args.output_dir / f"{name}.jsonl"
        summary_path = args.output_dir / f"{name}.summary.json"
        changes_path = args.output_dir / f"{name}.changes.json"
        write_jsonl(pred_path, candidate)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n")
        results.append(
            {
                "policy": name,
                "output": str(pred_path),
                "output_sha256": sha256(pred_path),
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
                "changes": str(changes_path),
                "changes_sha256": sha256(changes_path),
                "changed_rows": len(changes),
                "dropped_values": sum(len(change["dropped"]) for change in changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "award_f1": summary[RELATION]["macro-f1"],
                "delta_macro_f1": summary["*** All Relations ***"]["macro-f1"] - baseline_macro,
                "sample_changes": changes[:10],
            }
        )

    results.sort(key=lambda result: (result["macro_f1"], result["award_f1"]), reverse=True)
    report = {
        "predictions": str(args.predictions),
        "predictions_sha256": sha256(args.predictions),
        "gold": str(args.gold),
        "baseline_summary": baseline_summary,
        "runs": results,
    }
    report_path = args.output_dir / "award_tiny_surface_artifact_probe_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "sha256": sha256(report_path),
                "baseline_macro_f1": baseline_macro,
                "best": results[:3],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
