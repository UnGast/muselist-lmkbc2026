#!/usr/bin/env python3
"""Audit saved full-row candidates against the current validation high-water."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_predictions, read_jsonl


RELATIONS = {
    "awardWonBy": 10,
    "companyTradesAtStockExchange": 100,
    "countryLandBordersCountry": 68,
    "hasArea": 100,
    "hasCapacity": 100,
    "personHasCityOfDeath": 100,
}

EXCLUDE_MARKERS = [
    ".responses.",
    ".pack.",
    "row_oracle",
    "non_candidate",
    "nonpackageable",
    "oracle_non_candidate",
    "diagnostic_combos",
    "latest_crossfit_weak_relations/",
    "latest_crossfit_weak_relations_clean2",
    "numeric_crossfit_selection_clean",
    "numeric_crossfit_selection/",
    "crossfit_candidate_selection.jsonl",
    "capacity_award_relation_crossfit_clean",
    "exactprune",
    "exact_prune",
    "contaminated",
    "with_gold",
    "error_rows",
    "prompt_priority",
    "raw.jsonl",
    "source_rows",
    "val_balanced_smoke",
    "train.jsonl",
    "test.jsonl",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape_ok(rows: list[dict[str, Any]]) -> bool:
    counts = {relation: 0 for relation in RELATIONS}
    for row in rows:
        relation = row.get("Relation")
        if relation not in counts:
            return False
        if not isinstance(row.get("SubjectEntity"), str) or "ObjectEntities" not in row:
            return False
        counts[relation] += 1
    return counts == RELATIONS


def reason_to_skip(path: Path) -> str:
    text = str(path)
    lowered = text.lower()
    for marker in EXCLUDE_MARKERS:
        if marker.lower() in lowered:
            return f"excluded marker {marker}"
    if path.name.endswith(".summary.json") or path.name.endswith(".report.json"):
        return "not predictions jsonl"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs/api_smoke"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=50)
    args = parser.parse_args()

    gold = read_jsonl(args.gold)
    baseline_rows = read_jsonl(args.baseline)
    baseline_summary = evaluate_predictions(baseline_rows, gold)
    baseline_macro = baseline_summary["*** All Relations ***"]["macro-f1"]
    baseline_rel = {
        relation: baseline_summary[relation]["macro-f1"]
        for relation in RELATIONS
    }

    scanned = []
    skipped = []
    for path in sorted(args.runs.glob("**/*.jsonl")):
        skip = reason_to_skip(path)
        if skip:
            skipped.append({"path": str(path), "reason": skip})
            continue
        try:
            rows = read_jsonl(path)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"path": str(path), "reason": repr(exc)})
            continue
        if not shape_ok(rows):
            skipped.append({"path": str(path), "reason": f"shape mismatch rows={len(rows)}"})
            continue
        summary = evaluate_predictions(rows, gold)
        macro = summary["*** All Relations ***"]["macro-f1"]
        scanned.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "macro_f1": macro,
                "delta_macro_f1": macro - baseline_macro,
                "relations": {
                    relation: {
                        "f1": summary[relation]["macro-f1"],
                        "delta": summary[relation]["macro-f1"] - baseline_rel[relation],
                        "p": summary[relation]["macro-p"],
                        "r": summary[relation]["macro-r"],
                    }
                    for relation in RELATIONS
                },
            }
        )

    scanned.sort(key=lambda row: row["macro_f1"], reverse=True)
    report = {
        "goal": "audit saved clean full-row candidates against current high-water",
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_macro,
        "gold": str(args.gold),
        "runs": str(args.runs),
        "scanned_count": len(scanned),
        "skipped_count": len(skipped),
        "top": scanned[: args.top_n],
        "above_baseline": [row for row in scanned if row["macro_f1"] > baseline_macro],
        "skipped_sample": skipped[:200],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "baseline_macro_f1": baseline_macro,
                "scanned_count": len(scanned),
                "above_baseline_count": len(report["above_baseline"]),
                "top": report["top"][:10],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
