#!/usr/bin/env python3
"""Build submission probes from broader same-model Gemma response packs."""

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
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_broader_gemma_test_packs_v2"
DEFAULT_BASELINE = (
    ROOT
    / "runs"
    / "submission"
    / "submission_award_duplicate_cleanup_jsonfix_award_title_single_suffix_area_top4_capacity_nearest_cap6_area_scale_probe.jsonl"
)
DEFAULT_INPUT = ROOT / "data" / "test.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "submission_broader_gemma_probe_build"

RELATION_BY_STEM = {
    "area_single_s3": "hasArea",
    "capacity_context_s1": "hasCapacity",
    "capacity_context_s3": "hasCapacity",
    "capacity_official_s3": "hasCapacity",
    "deathcity_place_recall_s3": "personHasCityOfDeath",
    "deathcity_strict_s5": "personHasCityOfDeath",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_responses(pack_dir: Path) -> list[Path]:
    return [path.with_suffix("").with_suffix(".responses.jsonl") for path in sorted(pack_dir.glob("*.pack.jsonl"))]


def validate_shape(rows: list[dict[str, Any]], input_rows: list[dict[str, Any]]) -> None:
    if len(rows) != len(input_rows):
        raise SystemExit(f"Row count mismatch: predictions={len(rows)} input={len(input_rows)}")
    for index, (pred, source) in enumerate(zip(rows, input_rows, strict=True), start=1):
        if pred["SubjectEntity"] != source["SubjectEntity"] or pred["Relation"] != source["Relation"]:
            raise SystemExit(f"Row {index} key mismatch: {pred} != {source}")


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def package_submission(jsonl_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, arcname="submission.jsonl")


def import_response_file(responses: Path, output_dir: Path, min_count: int) -> Path:
    rows = read_jsonl(responses)
    raw_rows = []
    grouped = defaultdict(list)
    meta = {}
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
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}

    predictions = []
    for key, samples in sorted(grouped.items()):
        relation = meta[key]["Relation"]
        predictions.append(prediction_row(meta[key], aggregate_samples(relation, samples, None, min_count)))

    run_dir = output_dir / "imported" / responses.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "raw.jsonl", raw_rows)
    predictions_path = run_dir / "predictions.jsonl"
    write_jsonl(predictions_path, predictions)
    return predictions_path


def relation_from_response(path: Path) -> str:
    stem = path.name.removesuffix(".responses.jsonl")
    if stem not in RELATION_BY_STEM:
        raise SystemExit(f"No relation mapping for response file: {path}")
    return RELATION_BY_STEM[stem]


def merge_relation(
    baseline_rows: list[dict[str, Any]],
    input_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
    relation: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    component_index = {(row["SubjectEntity"], row["Relation"]): row for row in component_rows}
    merged = deepcopy(baseline_rows)
    changes = []
    for row in merged:
        if row["Relation"] != relation:
            continue
        key = (row["SubjectEntity"], row["Relation"])
        if key not in component_index:
            continue
        old = canonical_objects(row)
        new = canonical_objects(component_index[key])
        if old == new:
            continue
        row["ObjectEntities"] = new
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "old_count": len(old),
                "new_count": len(new),
                "old": "|".join(old),
                "new": "|".join(new),
            }
        )
    validate_shape(merged, input_rows)
    return merged, changes


def write_probe(
    output_dir: Path,
    name: str,
    rows: list[dict[str, Any]],
    changes: list[dict[str, Any]],
) -> dict[str, Any]:
    jsonl_path = output_dir / f"{name}.jsonl"
    write_jsonl(jsonl_path, rows)
    changes_path = output_dir / f"{name}.changes.tsv"
    write_tsv(changes_path, changes, ["SubjectEntity", "Relation", "old_count", "new_count", "old", "new"])
    zip_path = output_dir / f"{name}.zip"
    package_submission(jsonl_path, zip_path)
    return {
        "jsonl": str(jsonl_path),
        "zip": str(zip_path),
        "changes": str(changes_path),
        "changed_rows": len(changes),
        "sha256": {
            "jsonl": sha256(jsonl_path),
            "zip": sha256(zip_path),
            "changes": sha256(changes_path),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--response", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--name-prefix", default="broader_gemma")
    parser.add_argument("--min-count", type=int, default=1)
    args = parser.parse_args()

    responses = args.response or expected_responses(args.pack_dir)
    missing = [path for path in responses if not path.exists()]
    if missing:
        print("Missing response files:")
        for path in missing:
            print(f"- {path}")
        raise SystemExit(
            "Run scripts/run_openai_prompt_pack.py for each exported pack first, then rerun this builder."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    input_rows = read_jsonl(args.input)
    validate_shape(baseline_rows, input_rows)

    imported = []
    probes = {}
    for response in responses:
        relation = relation_from_response(response)
        predictions_path = import_response_file(response, args.output_dir, args.min_count)
        component_rows = read_jsonl(predictions_path)
        probe_name = f"{args.name_prefix}_{response.name.removesuffix('.responses.jsonl')}_replace"
        merged_rows, changes = merge_relation(baseline_rows, input_rows, component_rows, relation)
        probes[probe_name] = write_probe(args.output_dir, probe_name, merged_rows, changes)
        imported.append(
            {
                "response": str(response),
                "relation": relation,
                "predictions": str(predictions_path),
                "prediction_sha256": sha256(predictions_path),
            }
        )

    report = {
        "baseline": str(args.baseline),
        "input": str(args.input),
        "pack_dir": str(args.pack_dir),
        "min_count": args.min_count,
        "imported": imported,
        "probes": probes,
    }
    report_path = args.output_dir / f"{args.name_prefix}.report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
