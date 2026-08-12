#!/usr/bin/env python3
"""Inventory saved hasCapacity signal across run summaries.

This is a diagnostic index over existing artifacts. It does not create a
candidate and should not be used as validation-row selection evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


CAPACITY = "hasCapacity"
MACRO_KEYS = ("macro-f1", "macro_f1")
PRECISION_KEYS = ("macro-p", "macro_precision", "macro_p")
RECALL_KEYS = ("macro-r", "macro_recall", "macro_r")
BAD_PATH_MARKERS = (
    "oracle",
    "non_candidate",
    "row_oracle",
    "contaminated",
)
VALIDATION_SELECTOR_MARKERS = (
    "crossfit_candidate_selection",
    "relation_crossfit",
    "diagnostic_nonpackageable",
    "latest_crossfit_weak_relations",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_number(mapping: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def infer_scope(path: Path) -> str:
    text = str(path).lower()
    if "train" in text:
        return "train"
    if "val" in text or "validation" in text:
        return "validation"
    if "test" in text or "hidden" in text:
        return "test_or_hidden"
    return "unknown"


def extract_capacity_metrics(data: Any) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    metrics = data.get(CAPACITY)
    if isinstance(metrics, dict):
        f1 = first_number(metrics, MACRO_KEYS)
        if f1 is not None:
            return {
                "capacity_f1": f1,
                "capacity_precision": first_number(metrics, PRECISION_KEYS),
                "capacity_recall": first_number(metrics, RECALL_KEYS),
            }
    result = data.get("result")
    if isinstance(result, dict):
        rel_f1 = result.get("relation_macro_f1")
        if isinstance(rel_f1, dict) and isinstance(rel_f1.get(CAPACITY), (int, float)):
            rel_p = result.get("relation_macro_precision") if isinstance(result.get("relation_macro_precision"), dict) else {}
            rel_r = result.get("relation_macro_recall") if isinstance(result.get("relation_macro_recall"), dict) else {}
            return {
                "capacity_f1": float(rel_f1[CAPACITY]),
                "capacity_precision": rel_p.get(CAPACITY),
                "capacity_recall": rel_r.get(CAPACITY),
            }
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs/api_smoke"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=80)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for path in sorted(args.runs.rglob("*.json")):
        name = path.name.lower()
        if not (name.endswith("summary.json") or name.endswith("report.json")):
            continue
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            rows.append({"path": str(path), "error": repr(exc)})
            continue
        metrics = extract_capacity_metrics(data)
        if not metrics:
            continue
        path_text = str(path).lower()
        flagged_path = any(marker in path_text for marker in BAD_PATH_MARKERS)
        validation_selector = any(marker in path_text for marker in VALIDATION_SELECTOR_MARKERS)
        rows.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "scope": infer_scope(path),
                "flagged_path": flagged_path,
                "validation_selector_path": validation_selector,
                **metrics,
            }
        )

    clean_rows = [
        row
        for row in rows
        if not row.get("flagged_path") and not row.get("validation_selector_path")
    ]
    top_all = sorted(rows, key=lambda row: row.get("capacity_f1", -1), reverse=True)[: args.top_n]
    top_clean = sorted(clean_rows, key=lambda row: row.get("capacity_f1", -1), reverse=True)[: args.top_n]
    by_scope: dict[str, list[dict[str, Any]]] = {}
    for row in clean_rows:
        by_scope.setdefault(str(row["scope"]), []).append(row)
    top_clean_by_scope = {
        scope: sorted(items, key=lambda row: row.get("capacity_f1", -1), reverse=True)[:20]
        for scope, items in sorted(by_scope.items())
    }

    report = {
        "runs": str(args.runs),
        "scanned_capacity_items": len(rows),
        "clean_capacity_items": len(clean_rows),
        "flagged_capacity_items": sum(1 for row in rows if row.get("flagged_path")),
        "validation_selector_items": sum(1 for row in rows if row.get("validation_selector_path")),
        "top_all": top_all,
        "top_clean": top_clean,
        "top_clean_by_scope": top_clean_by_scope,
        "interpretation": [
            "This is a saved-artifact inventory, not a candidate selector.",
            "Rows with oracle/non-candidate/contaminated path markers are flagged and excluded from clean rankings.",
            "Rows with cross-fit/diagnostic selector path markers are also excluded from clean rankings because they may encode validation-label selection.",
            "High validation-only capacity scores are not hidden-test evidence unless the underlying policy was selected without validation labels.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output)}, indent=2))


if __name__ == "__main__":
    main()
