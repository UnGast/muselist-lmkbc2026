#!/usr/bin/env python3
"""Evaluate or build current-empty fallback recall candidates.

The companion selector writes source rows where the current prediction is empty.
This script imports completed responses for those rows and applies a fixed
fallback-empty policy to a full baseline prediction file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    NUMERIC_RELATIONS,
    aggregate_samples,
    canonical_objects,
    evaluate_predictions,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "SubjectEntity",
        "Relation",
        "old_count",
        "source_count",
        "new_count",
        "old",
        "source",
        "new",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def package_submission(jsonl_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, arcname="submission.jsonl")


def import_responses(responses: Path, output_dir: Path, min_count: int) -> tuple[Path, Path]:
    rows = read_jsonl(responses)
    raw_rows = []
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    meta: dict[tuple[int, str, str], dict[str, str]] = {}

    for row in rows:
        raw = raw_content(row)
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(raw)
        if row["Relation"] in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in parsed):
            parsed = parse_numeric_candidates(raw)
        raw_rows.append(
            {
                "request_id": row.get("request_id"),
                "row_index": row["row_index"],
                "sample_index": row["sample_index"],
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "raw": raw,
                "parsed": parsed,
            }
        )
        sample_key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[sample_key].append(parsed)
        meta[sample_key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}

    predictions = []
    for sample_key, samples in sorted(grouped.items()):
        relation = meta[sample_key]["Relation"]
        predictions.append(prediction_row(meta[sample_key], aggregate_samples(relation, samples, None, min_count)))

    run_dir = output_dir / "imported" / f"{responses.stem}_min{min_count}"
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / "raw.jsonl"
    predictions_path = run_dir / "predictions.jsonl"
    write_jsonl(raw_path, raw_rows)
    write_jsonl(predictions_path, predictions)
    return raw_path, predictions_path


def validate_shape(rows: list[dict[str, Any]], source_rows: list[dict[str, Any]]) -> None:
    if len(rows) != len(source_rows):
        raise SystemExit(f"Row count mismatch: predictions={len(rows)} source={len(source_rows)}")
    for index, (row, source) in enumerate(zip(rows, source_rows, strict=True), start=1):
        if key(row) != key(source):
            raise SystemExit(f"Row {index} key mismatch: {key(row)} != {key(source)}")


def apply_fallback_empty(
    baseline_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    allowed = {key(row) for row in source_rows}
    component_by_key = {key(row): canonical_objects(row) for row in component_rows}
    rows = deepcopy(baseline_rows)
    changes = []
    for row in rows:
        row_key = key(row)
        if row_key not in allowed:
            continue
        old = canonical_objects(row)
        if old:
            raise SystemExit(f"Selected row is not empty in baseline: {row_key}")
        source = component_by_key.get(row_key, [])
        if not source:
            continue
        row["ObjectEntities"] = source
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "old_count": len(old),
                "source_count": len(source),
                "new_count": len(source),
                "old": "|".join(old),
                "source": "|".join(source),
                "new": "|".join(source),
            }
        )
    return rows, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source-rows", type=Path, required=True)
    parser.add_argument("--responses", type=Path, action="append", default=[])
    parser.add_argument("--component", type=Path, action="append", default=[])
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="current_empty_fallback")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()

    if not args.responses and not args.component:
        raise SystemExit("Provide at least one --responses or --component file.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    source_rows = read_jsonl(args.source_rows)
    if args.input:
        validate_shape(baseline_rows, read_jsonl(args.input))

    components = []
    imported = []
    for responses in args.responses:
        raw_path, predictions_path = import_responses(responses, args.output_dir, args.min_count)
        components.extend(read_jsonl(predictions_path))
        imported.append(
            {
                "responses": str(responses),
                "raw": str(raw_path),
                "predictions": str(predictions_path),
                "sha256": {
                    "responses": sha256(responses),
                    "raw": sha256(raw_path),
                    "predictions": sha256(predictions_path),
                },
            }
        )
    for component in args.component:
        components.extend(read_jsonl(component))
        imported.append({"component": str(component), "sha256": {"component": sha256(component)}})

    merged_rows, changes = apply_fallback_empty(baseline_rows, source_rows, components)
    output_path = args.output_dir / f"{args.name}.jsonl"
    changes_path = args.output_dir / f"{args.name}.changes.tsv"
    write_jsonl(output_path, merged_rows)
    write_tsv(changes_path, changes)

    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "source_rows": str(args.source_rows),
        "min_count": args.min_count,
        "policy": "fallback_empty",
        "imported": imported,
        "output": str(output_path),
        "changes": str(changes_path),
        "changed_rows": len(changes),
        "sha256": {
            "baseline": sha256(args.baseline),
            "source_rows": sha256(args.source_rows),
            "output": sha256(output_path),
            "changes": sha256(changes_path),
        },
    }
    if args.gold:
        summary = evaluate_predictions(merged_rows, read_jsonl(args.gold))
        summary_path = args.output_dir / f"{args.name}.summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        report["summary"] = str(summary_path)
        report["summary_sha256"] = sha256(summary_path)
        report["macro_f1"] = summary["*** All Relations ***"]["macro-f1"]
        report["relations"] = {
            relation: {
                "macro_f1": values["macro-f1"],
                "macro_p": values["macro-p"],
                "macro_r": values["macro-r"],
            }
            for relation, values in sorted(summary.items())
            if relation != "*** All Relations ***"
        }
    if args.package:
        zip_path = args.output_dir / f"{args.name}.zip"
        package_submission(output_path, zip_path)
        report["zip"] = str(zip_path)
        report["sha256"]["zip"] = sha256(zip_path)

    report_path = args.output_dir / f"{args.name}.report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "changed_rows": len(changes), "macro_f1": report.get("macro_f1")}, indent=2))


if __name__ == "__main__":
    main()
