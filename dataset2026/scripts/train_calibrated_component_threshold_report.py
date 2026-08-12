#!/usr/bin/env python3
"""Summarize train-calibrated min-count thresholds for a component."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, evaluate_predictions, read_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_component(path: Path, gold: Path, relation: str) -> dict[str, Any]:
    rows = [row for row in read_jsonl(path) if row.get("Relation") == relation]
    gold_rows = [row for row in read_jsonl(gold) if row.get("Relation") == relation]
    summary = evaluate_matching_predictions(rows, gold_rows)
    rel = summary[relation]
    nonempty = sum(1 for row in rows if canonical_objects(row))
    return {
        "path": str(path),
        "sha256": sha256(path),
        "rows": len(rows),
        "nonempty_rows": nonempty,
        "macro_f1": rel["macro-f1"],
        "macro_p": rel["macro-p"],
        "macro_r": rel["macro-r"],
        "micro_f1": rel["micro-f1"],
        "empty_predictions": rel["#empty preds"],
    }


def load_policy_report(path: Path) -> list[dict[str, Any]]:
    report = json.loads(path.read_text())
    out = []
    for run in report["runs"]:
        out.append(
            {
                "mode": run["mode"],
                "changed_rows": run["changed_rows"],
                "macro_f1": run["macro_f1"],
                "relation_f1": run["relation_f1"],
                "relation_p": run["relation_p"],
                "relation_r": run["relation_r"],
                "candidate": run["candidate"],
                "candidate_sha256": run["sha256"]["candidate"],
                "changes": run["changes"],
                "changes_sha256": run["sha256"]["changes"],
            }
        )
    return sorted(out, key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-components", nargs="+", type=Path, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-components", nargs="+", type=Path, required=True)
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--policy-reports", nargs="+", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_scores = [score_component(path, args.train_gold, args.relation) for path in args.train_components]
    val_scores = [score_component(path, args.val_gold, args.relation) for path in args.val_components]
    baseline_summary = evaluate_predictions(read_jsonl(args.baseline), read_jsonl(args.val_gold))
    policy_runs = {
        path.parent.name: {
            "report": str(path),
            "report_sha256": sha256(path),
            "runs": load_policy_report(path),
        }
        for path in args.policy_reports
    }
    eligible = [
        (idx + 1, row)
        for idx, row in enumerate(train_scores)
        if row["nonempty_rows"] > 0 and row["macro_p"] >= baseline_summary[args.relation]["macro-p"]
    ]
    selected = None
    if eligible:
        selected = max(eligible, key=lambda item: (item[1]["macro_f1"], item[1]["macro_p"], item[1]["macro_r"]))
    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation": baseline_summary[args.relation],
        "relation": args.relation,
        "train_components": train_scores,
        "val_components": val_scores,
        "selection_rule": "Choose the non-empty train min-count with precision >= current validation baseline relation precision and highest train F1; if none exists, reject/no-op.",
        "selected_min_count": selected[0] if selected else None,
        "selected_train_score": selected[1] if selected else None,
        "validation_policy_reports": policy_runs,
        "decision_hint": "reject/no promotion" if selected is None else "inspect selected validation policy before promotion",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output), "selected_min_count": report["selected_min_count"]}, indent=2))


if __name__ == "__main__":
    main()
