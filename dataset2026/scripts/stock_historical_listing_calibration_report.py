#!/usr/bin/env python3
"""Calibrate stock historical-listing responses on a labeled split."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import aggregate_samples, canonical_objects, evaluate_matching_predictions, parse_object_list, read_jsonl, write_jsonl


RELATION = "companyTradesAtStockExchange"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_predictions(responses: Path, output_dir: Path, min_count: int) -> Path:
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    meta: dict[tuple[int, str, str], dict[str, str]] = {}
    raw_rows = []
    for row in read_jsonl(responses):
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(raw_content(row))
        key = (int(row["row_index"]), row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}
        raw_rows.append(
            {
                "request_id": row.get("request_id"),
                "row_index": row.get("row_index"),
                "sample_index": row.get("sample_index"),
                "SubjectEntity": row.get("SubjectEntity"),
                "Relation": row.get("Relation"),
                "raw": raw_content(row),
                "parsed": parsed,
            }
        )

    predictions = []
    for key, samples in sorted(grouped.items()):
        predictions.append(
            {
                **meta[key],
                "ObjectEntities": aggregate_samples(meta[key]["Relation"], samples, threshold=0.0, min_count=min_count),
            }
        )

    run_dir = output_dir / f"imported_min{min_count}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "raw.jsonl", raw_rows)
    path = run_dir / "predictions.jsonl"
    write_jsonl(path, predictions)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-counts", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold_rows = [row for row in read_jsonl(args.gold) if row.get("Relation") == RELATION]
    report: dict[str, Any] = {
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "gold_rows": len(gold_rows),
        "runs": [],
    }
    for min_count in args.min_counts:
        predictions_path = import_predictions(args.responses, args.output_dir, min_count)
        predictions = read_jsonl(predictions_path)
        summary = evaluate_matching_predictions(predictions, gold_rows)
        non_empty = sum(1 for row in predictions if canonical_objects(row))
        summary_path = predictions_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        report["runs"].append(
            {
                "min_count": min_count,
                "predictions": str(predictions_path),
                "predictions_sha256": sha256(predictions_path),
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
                "non_empty_rows": non_empty,
                "stock_f1": summary[RELATION]["macro-f1"],
                "stock_p": summary[RELATION]["macro-p"],
                "stock_r": summary[RELATION]["macro-r"],
            }
        )

    report["runs"].sort(key=lambda row: (row["stock_f1"], row["stock_p"]), reverse=True)
    report_path = args.output_dir / "stock_historical_listing_calibration_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:3]}, indent=2))


if __name__ == "__main__":
    main()
