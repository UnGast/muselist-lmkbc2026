#!/usr/bin/env python3
"""Diagnose symmetric closure for country-land-border predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VALIDATION_BASELINE = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260625_latest_area_scale_variant_sweep"
    / "area_scale_0p1_min1_max100_append_cap3.jsonl"
)
DEFAULT_TEST_BASELINE = (
    ROOT
    / "runs"
    / "submission"
    / "submission_award_duplicate_cleanup_jsonfix_award_title_single_suffix_area_top4_capacity_nearest_cap6_area_scale_probe.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_border_symmetry_closure"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def subject_display(rows: list[dict[str, Any]]) -> dict[str, str]:
    return {
        normalize_string(row["SubjectEntity"]): row["SubjectEntity"]
        for row in rows
        if row.get("Relation") == "countryLandBordersCountry"
    }


def apply_border_symmetry(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = deepcopy(rows)
    subjects = subject_display(out)
    border_rows = {
        normalize_string(row["SubjectEntity"]): row
        for row in out
        if row.get("Relation") == "countryLandBordersCountry"
    }
    additions: dict[str, list[str]] = {key: [] for key in border_rows}
    for src_norm, row in border_rows.items():
        src_display = subjects[src_norm]
        for obj in canonical_objects(row):
            dst_norm = normalize_string(obj)
            if dst_norm in border_rows:
                additions[dst_norm].append(src_display)

    changes = []
    for subject_norm, row in border_rows.items():
        old = canonical_objects(row)
        seen = {normalize_string(obj) for obj in old}
        new = old[:]
        added = []
        for value in additions.get(subject_norm, []):
            norm = normalize_string(value)
            if norm and norm not in seen:
                new.append(value)
                seen.add(norm)
                added.append(value)
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old_count": len(old),
                    "new_count": len(new),
                    "added": "|".join(added),
                    "old": "|".join(old),
                    "new": "|".join(new),
                }
            )
    return out, changes


def package_submission(jsonl_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, arcname="submission.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-baseline", type=Path, default=DEFAULT_VALIDATION_BASELINE)
    parser.add_argument("--test-baseline", type=Path, default=DEFAULT_TEST_BASELINE)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--test-input", type=Path, default=ROOT / "data" / "test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_rows = read_jsonl(args.validation_baseline)
    gold_rows = read_jsonl(args.gold)
    val_closed, val_changes = apply_border_symmetry(val_rows)
    val_path = args.output_dir / "validation_border_symmetry_closure.jsonl"
    write_jsonl(val_path, val_closed)
    val_summary = evaluate_predictions(val_closed, gold_rows)
    val_summary_path = val_path.with_suffix(".summary.json")
    val_summary_path.write_text(json.dumps(val_summary, indent=2, ensure_ascii=False) + "\n")
    val_changes_path = val_path.with_suffix(".changes.tsv")
    write_tsv(val_changes_path, val_changes, ["SubjectEntity", "old_count", "new_count", "added", "old", "new"])

    test_rows = read_jsonl(args.test_baseline)
    test_closed, test_changes = apply_border_symmetry(test_rows)
    test_path = args.output_dir / "test_border_symmetry_closure.jsonl"
    write_jsonl(test_path, test_closed)
    test_changes_path = test_path.with_suffix(".changes.tsv")
    write_tsv(test_changes_path, test_changes, ["SubjectEntity", "old_count", "new_count", "added", "old", "new"])
    zip_path = args.output_dir / "test_border_symmetry_closure.zip"
    package_submission(test_path, zip_path)

    input_rows = read_jsonl(args.test_input)
    shape_ok = len(test_closed) == len(input_rows) and all(
        pred["SubjectEntity"] == source["SubjectEntity"] and pred["Relation"] == source["Relation"]
        for pred, source in zip(test_closed, input_rows, strict=True)
    )

    base_summary = evaluate_predictions(val_rows, gold_rows)
    report = {
        "validation_baseline": str(args.validation_baseline),
        "test_baseline": str(args.test_baseline),
        "gold": str(args.gold),
        "baseline_macro_f1": base_summary["*** All Relations ***"]["macro-f1"],
        "baseline_border_f1": base_summary["countryLandBordersCountry"]["macro-f1"],
        "validation_output": str(val_path),
        "validation_summary": str(val_summary_path),
        "validation_changes": str(val_changes_path),
        "validation_changed_rows": len(val_changes),
        "validation_macro_f1": val_summary["*** All Relations ***"]["macro-f1"],
        "validation_border_f1": val_summary["countryLandBordersCountry"]["macro-f1"],
        "test_output": str(test_path),
        "test_zip": str(zip_path),
        "test_changes": str(test_changes_path),
        "test_changed_rows": len(test_changes),
        "test_shape_ok": shape_ok,
        "sha256": {
            "validation_output": sha256(val_path),
            "validation_summary": sha256(val_summary_path),
            "validation_changes": sha256(val_changes_path),
            "test_output": sha256(test_path),
            "test_zip": sha256(zip_path),
            "test_changes": sha256(test_changes_path),
        },
    }
    report_path = args.output_dir / "border_symmetry_closure_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Report SHA-256: {sha256(report_path)}")


if __name__ == "__main__":
    main()
