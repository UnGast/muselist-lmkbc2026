#!/usr/bin/env python3
"""Try semantically motivated numeric unit-conversion variants.

This is intentionally narrow: add area values that correspond to common unit
confusions (square miles, hectares, acres) and score whether the extra recall
is worth the precision loss. The script does not inspect hidden labels.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_predictions, parse_float, read_jsonl, write_jsonl


AREA_FACTORS: dict[str, float] = {
    "km2_to_sqmi": 0.3861021585,
    "sqmi_to_km2": 2.5899881103,
    "km2_to_hectare": 100.0,
    "hectare_to_km2": 0.01,
    "km2_to_acre": 247.10538147,
    "acre_to_km2": 0.0040468564,
}


def format_number(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if abs(value) >= 10:
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{value:.6f}".rstrip("0").rstrip(".")


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro(summary: dict[str, dict[str, float]]) -> float:
    return summary["*** All Relations ***"]["macro-f1"]


def relation_f1(summary: dict[str, dict[str, float]], relation: str) -> float:
    return summary[relation]["macro-f1"]


def changed_rows(base_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    changes = []
    for base, new in zip(base_rows, new_rows, strict=True):
        if base.get("ObjectEntities", []) != new.get("ObjectEntities", []):
            changes.append(
                {
                    "SubjectEntity": base["SubjectEntity"],
                    "Relation": base["Relation"],
                    "before": base.get("ObjectEntities", []),
                    "after": new.get("ObjectEntities", []),
                }
            )
    return changes


def add_factor(rows: list[dict[str, Any]], factor: float, *, min_value: float, max_preds: int) -> list[dict[str, Any]]:
    out = copy.deepcopy(rows)
    for row in out:
        if row["Relation"] != "hasArea":
            continue
        existing = [str(x) for x in row.get("ObjectEntities", []) if isinstance(x, str)]
        additions = []
        for value in existing:
            parsed = parse_float(value)
            if parsed is None or parsed < min_value:
                continue
            converted = parsed * factor
            if converted <= 0:
                continue
            additions.append(format_number(converted))
        seen = {x.strip() for x in existing}
        for addition in additions:
            if len(existing) >= max_preds:
                break
            if addition not in seen:
                existing.append(addition)
                seen.add(addition)
        row["ObjectEntities"] = existing
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-values", type=float, nargs="+", default=[0.0, 10.0, 100.0, 1000.0])
    parser.add_argument("--max-preds", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    args = parser.parse_args()

    base_rows = read_jsonl(args.candidate)
    gold_rows = read_jsonl(args.gold)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_summary = evaluate_predictions(base_rows, gold_rows)
    report: dict[str, Any] = {
        "candidate": str(args.candidate),
        "gold": str(args.gold),
        "base_macro_f1": macro(base_summary),
        "base_hasArea_f1": relation_f1(base_summary, "hasArea"),
        "runs": [],
    }

    for name, factor in AREA_FACTORS.items():
        for min_value in args.min_values:
            for max_preds in args.max_preds:
                rows = add_factor(base_rows, factor, min_value=min_value, max_preds=max_preds)
                summary = evaluate_predictions(rows, gold_rows)
                changes = changed_rows(base_rows, rows)
                stem = f"area_unit_{name}_min{min_value:g}_max{max_preds}"
                out_path = args.out_dir / f"{stem}.jsonl"
                write_jsonl(out_path, rows)
                report["runs"].append(
                    {
                        "name": stem,
                        "factor": factor,
                        "min_value": min_value,
                        "max_preds": max_preds,
                        "path": str(out_path),
                        "sha256": file_sha(out_path),
                        "changed_rows": len(changes),
                        "macro_f1": macro(summary),
                        "hasArea_f1": relation_f1(summary, "hasArea"),
                        "delta_macro_f1": macro(summary) - macro(base_summary),
                        "delta_hasArea_f1": relation_f1(summary, "hasArea") - relation_f1(base_summary, "hasArea"),
                        "sample_changes": changes[:10],
                    }
                )

    report["runs"].sort(key=lambda item: (item["macro_f1"], item["hasArea_f1"]), reverse=True)
    report_path = args.out_dir / "semantic_numeric_conversion_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "sha256": file_sha(report_path), "best": report["runs"][:5]}, indent=2))


if __name__ == "__main__":
    main()
