#!/usr/bin/env python3
"""Inventory saved response files for overlooked validation signal.

For each saved ``*.responses.jsonl`` file, parse responses with the same logic
as ``import_responses.py``, aggregate min-count variants, and compare the
candidate against a current reference on the exact same validation rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    aggregate_samples,
    evaluate_matching_predictions,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
)


NUMERIC_RELATIONS = {"hasArea", "hasCapacity"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def parse_response_row(row: dict[str, Any]) -> list[str]:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(raw_content(row))
    if row["Relation"] in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in parsed):
        parsed = parse_numeric_candidates(raw_content(row))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses-root", type=Path, default=Path("runs/api_smoke"))
    parser.add_argument(
        "--current",
        type=Path,
        default=Path(
            "runs/api_smoke/scads_20260628_stock_empty_historical_on_validation_stack/"
            "pair2000_award70_area_support_plus_stock_empty_historical.jsonl"
        ),
    )
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/api_smoke/scads_20260701_saved_response_signal_inventory/saved_response_signal_inventory_report.json"),
    )
    parser.add_argument("--min-rows", type=int, default=10)
    parser.add_argument("--min-counts", type=int, nargs="*", default=[1, 2, 3])
    parser.add_argument("--keep-top", type=int, default=80)
    args = parser.parse_args()

    gold = read_jsonl(args.gold)
    gold_idx = {row_key(row): row for row in gold}
    current = read_jsonl(args.current)
    current_idx = {row_key(row): row for row in current}
    files = sorted(args.responses_root.glob("**/*.responses.jsonl"))
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for path in files:
        try:
            raw_rows = read_jsonl(path)
        except Exception as exc:  # noqa: BLE001 - inventory should keep scanning.
            errors.append({"path": str(path), "error": repr(exc)})
            continue
        if not raw_rows:
            continue

        grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
        meta: dict[tuple[int, str, str], dict[str, str]] = {}
        valid = 0
        for row in raw_rows:
            try:
                subject = row["SubjectEntity"]
                relation = row["Relation"]
                if (subject, relation) not in gold_idx:
                    continue
                key = (int(row.get("row_index", valid + 1)), subject, relation)
                grouped[key].append(parse_response_row(row))
                meta[key] = {"SubjectEntity": subject, "Relation": relation}
                valid += 1
            except Exception:
                continue

        if not grouped:
            continue

        for min_count in args.min_counts:
            preds = []
            for key, samples in sorted(grouped.items()):
                item = meta[key]
                preds.append(
                    prediction_row(item, aggregate_samples(item["Relation"], samples, None, min_count))
                )
            if len({row_key(row) for row in preds}) < args.min_rows:
                continue

            pred_subset = [row for row in preds if row_key(row) in current_idx]
            if len(pred_subset) < args.min_rows:
                continue
            current_subset = [current_idx[row_key(row)] for row in pred_subset]
            gold_subset = [gold_idx[row_key(row)] for row in pred_subset]

            try:
                candidate_summary = evaluate_matching_predictions(pred_subset, gold_subset)
                current_summary = evaluate_matching_predictions(current_subset, gold_subset)
            except Exception as exc:  # noqa: BLE001
                errors.append({"path": str(path), "min_count": min_count, "error": repr(exc)})
                continue

            relations = sorted({row["Relation"] for row in pred_subset})
            candidate_macro = candidate_summary["*** All Relations ***"]["macro-f1"]
            current_macro = current_summary["*** All Relations ***"]["macro-f1"]
            rows.append(
                {
                    "path": str(path),
                    "sha256": sha256(path),
                    "min_count": min_count,
                    "rows": len(pred_subset),
                    "relations": relations,
                    "candidate_macro_f1": candidate_macro,
                    "current_macro_f1": current_macro,
                    "delta_macro_f1": candidate_macro - current_macro,
                    "candidate_relation_f1": {
                        relation: candidate_summary[relation]["macro-f1"] for relation in relations if relation in candidate_summary
                    },
                    "current_relation_f1": {
                        relation: current_summary[relation]["macro-f1"] for relation in relations if relation in current_summary
                    },
                }
            )

    rows.sort(key=lambda row: (row["delta_macro_f1"], row["candidate_macro_f1"], row["rows"]), reverse=True)
    report = {
        "goal": "inventory saved response files for overlooked standalone/component signal on matching validation rows",
        "current": str(args.current),
        "current_sha256": sha256(args.current),
        "file_count": len(files),
        "scored_count": len(rows),
        "top_by_delta": rows[: args.keep_top],
        "errors": errors[:100],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(args.output),
                "sha256": sha256(args.output),
                "file_count": len(files),
                "scored_count": len(rows),
                "top10": rows[:10],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
