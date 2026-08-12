#!/usr/bin/env python3
"""Run or reconstruct the promoted Muse Glimmer v7 LM-KBC pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import run_fresh_muse_pipeline as v4
import run_fresh_muse_v5_pipeline as v5
from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, parse_object_list, prediction_row, read_jsonl, write_jsonl
from validate_final_candidate import validate_rows, validate_zip


ROOT = Path(__file__).resolve().parents[1]
MODEL = "meta/muse-glimmer-30b"
SYSTEM_ID = "lmkbc2026-muse-glimmer30b-august-v7-stock-rdf-fallback"
RELATION = "companyTradesAtStockExchange"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def stock_values(path: Path) -> dict[tuple[str, str], list[str]]:
    result: dict[tuple[str, str], list[str]] = {}
    for row in read_jsonl(path):
        key = str(row["SubjectEntity"]), str(row["Relation"])
        if key in result:
            raise SystemExit(f"Duplicate stock response for {key}")
        result[key] = [str(value) for value in parse_object_list(raw_content(row))]
    return result


def assemble(input_path: Path, base_rows: list[dict[str, Any]], stock_response: Path) -> list[dict[str, Any]]:
    base = {(str(row["SubjectEntity"]), str(row["Relation"])): canonical_objects(row) for row in base_rows}
    stock = stock_values(stock_response)
    output = []
    for row in read_jsonl(input_path):
        key = str(row["SubjectEntity"]), str(row["Relation"])
        values = base[key]
        if key[1] == RELATION and not values and stock.get(key):
            values = stock[key]
        output.append(prediction_row(row, values))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--responses-dir", type=Path, help="Directory containing v6 responses plus stock_rdf.responses.jsonl")
    parser.add_argument("--input", type=Path, help="Subject/relation input; defaults to the official split file")
    parser.add_argument("--train", type=Path, help="Released-train demonstrations; defaults to the official train file")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = args.input.resolve() if args.input else ROOT / "official_release_20260808" / ("val.jsonl" if args.split == "validation" else "test.jsonl")
    train_path = args.train.resolve() if args.train else ROOT / "official_release_20260808" / "train.jsonl"
    archived = args.responses_dir.resolve() if args.responses_dir else None

    base_dir = output_dir / "base_v6"
    base_command = [sys.executable, str(ROOT / "scripts" / "run_fresh_muse_v6_pipeline.py"), "--split", args.split, "--output-dir", str(base_dir)]
    base_command.extend(["--input", str(input_path), "--train", str(train_path)])
    if archived:
        base_command.extend(["--responses-dir", str(archived)])
    run(base_command)
    base_predictions = base_dir / "predictions.jsonl"

    pack_dir = output_dir / "packs"
    response_dir = output_dir / "responses"
    pack_dir.mkdir(exist_ok=True)
    response_dir.mkdir(exist_ok=True)
    stock_pack = pack_dir / "stock_rdf.pack.jsonl"
    run([
        sys.executable, str(ROOT / "scripts" / "export_source_cloze_stock_pack.py"),
        "--input", str(input_path), "--output", str(stock_pack), "--source-forms", "rdf",
        "--model", MODEL, "--temperature", "0", "--max-tokens", "512",
    ])
    stock_response = response_dir / "stock_rdf.responses.jsonl"
    if archived:
        source = archived / stock_response.name
        if not source.exists():
            raise SystemExit(f"Missing archived response file: {source}")
        shutil.copyfile(source, stock_response)
    else:
        v5.run_component(stock_pack, stock_response, 0.0, 1.0, 512, 8)
    v4.validate_response_coverage(stock_pack, stock_response)

    predictions = output_dir / "predictions.jsonl"
    write_jsonl(predictions, assemble(input_path, read_jsonl(base_predictions), stock_response))
    submission = output_dir / "submission.zip"
    v4.deterministic_zip(predictions, submission)
    validation = validate_rows(predictions, input_path)
    validate_zip(submission, predictions)
    validation["zip_valid"] = True
    (output_dir / "validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")

    changed = sum(
        canonical_objects(before) != canonical_objects(after)
        for before, after in zip(read_jsonl(base_predictions), read_jsonl(predictions), strict=True)
    )
    report: dict[str, Any] = {
        "system_id": SYSTEM_ID, "split": args.split, "model": MODEL,
        "input": str(input_path), "input_sha256": sha256(input_path), "train_sha256": sha256(train_path),
        "rows": len(read_jsonl(predictions)), "predictions_sha256": sha256(predictions),
        "submission_zip_sha256": sha256(submission), "base_v6_report": str(base_dir / "reconstruction_report.json"),
        "stock_rdf_pack_sha256": sha256(stock_pack), "stock_rdf_responses_sha256": sha256(stock_response),
        "stock_fallback_changed_rows": changed, "submission_validation": validation,
    }
    if args.split == "validation":
        report["metrics"] = evaluate_matching_predictions(read_jsonl(predictions), read_jsonl(input_path))
    (output_dir / "reconstruction_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
