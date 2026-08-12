#!/usr/bin/env python3
"""Sweep merge policies for capacity confidence components."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from capacity_confidence_calibration_report import predictions_from_responses
from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def dedupe(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = normalize_string(value)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def choose(old: list[str], new: list[str], mode: str) -> list[str]:
    if mode == "replace":
        return new
    if mode == "union":
        return dedupe(old + new)
    if mode == "fallback_empty":
        return new if not old and new else old
    if mode == "fallback_nonempty":
        return new if new else old
    if mode == "intersection":
        keys = {normalize_string(value) for value in new}
        return [value for value in old if normalize_string(value) in keys]
    raise ValueError(mode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)
    policies = []
    for min_confidence in ["low", "medium", "high"]:
        for min_count in [1, 2, 3, 4, 5]:
            component = predictions_from_responses(
                args.responses,
                gold_rows=gold_rows,
                min_confidence=min_confidence,
                min_count=min_count,
            )
            component_by_key = {row_key(row): row for row in component}
            for mode in ["replace", "union", "fallback_empty", "fallback_nonempty", "intersection"]:
                rows = []
                changes = []
                for row in baseline_rows:
                    if row.get("Relation") != "hasCapacity":
                        rows.append(copy.deepcopy(row))
                        continue
                    old = canonical_objects(row)
                    candidate = component_by_key[row_key(row)]
                    new_component = canonical_objects(candidate)
                    new = choose(old, new_component, mode)
                    out_row = copy.deepcopy(row)
                    out_row["ObjectEntities"] = new
                    rows.append(out_row)
                    if old != new:
                        changes.append(
                            {
                                "SubjectEntity": row["SubjectEntity"],
                                "min_confidence": min_confidence,
                                "min_count": min_count,
                                "mode": mode,
                                "old": old,
                                "component": new_component,
                                "new": new,
                            }
                        )
                stem = f"capacity_confidence_{min_confidence}_count{min_count}_{mode}"
                output = args.output_dir / f"{stem}.jsonl"
                summary_path = args.output_dir / f"{stem}.summary.json"
                changes_path = args.output_dir / f"{stem}.changes.json"
                write_jsonl(output, rows)
                summary = evaluate_predictions(rows, gold_rows)
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
                changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
                policies.append(
                    {
                        "min_confidence": min_confidence,
                        "min_count": min_count,
                        "mode": mode,
                        "changed_rows": len(changes),
                        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                        "capacity_f1": summary["hasCapacity"]["macro-f1"],
                        "capacity_p": summary["hasCapacity"]["macro-p"],
                        "capacity_r": summary["hasCapacity"]["macro-r"],
                        "output": str(output),
                        "output_sha256": sha256(output),
                        "summary": str(summary_path),
                        "summary_sha256": sha256(summary_path),
                        "changes": str(changes_path),
                        "changes_sha256": sha256(changes_path),
                    }
                )
    policies.sort(key=lambda row: (row["macro_f1"], row["capacity_f1"]), reverse=True)
    report = {
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_capacity_f1": baseline_summary["hasCapacity"]["macro-f1"],
        "policies": policies,
    }
    report_path = args.output_dir / "capacity_confidence_merge_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": policies[:10]}, indent=2))


if __name__ == "__main__":
    main()
