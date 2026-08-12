#!/usr/bin/env python3
"""Run or reconstruct the promoted Muse Glimmer v6 LM-KBC pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import run_fresh_muse_pipeline as v4
import run_fresh_muse_v5_pipeline as v5
from import_award_year_anchored import extract as extract_award
from import_responses_final_json import raw_content
from lmkbc_utils import (
    canonical_objects, evaluate_matching_predictions, normalize_string,
    prediction_row, read_jsonl, write_jsonl,
)
from validate_final_candidate import validate_rows, validate_zip


ROOT = Path(__file__).resolve().parents[1]
MODEL = "meta/muse-glimmer-30b"
SYSTEM_ID = "lmkbc2026-muse-glimmer30b-august-v6-award-era-union"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def era_values(path: Path) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    for row in read_jsonl(path):
        grouped[(str(row["SubjectEntity"]), str(row["Relation"]))].append(extract_award(raw_content(row)))
    result: dict[tuple[str, str], list[str]] = {}
    for key, samples in grouped.items():
        counts: Counter[str] = Counter()
        display: dict[str, str] = {}
        for sample in samples:
            for value in sample:
                normalized = normalize_string(value)
                if normalized:
                    counts[normalized] += 1
                    display.setdefault(normalized, value)
        result[key] = [display[value] for value, _ in counts.most_common()]
    return result


def assemble(input_path: Path, base_rows: list[dict[str, Any]], era_response: Path) -> list[dict[str, Any]]:
    base = {(str(row["SubjectEntity"]), str(row["Relation"])): canonical_objects(row) for row in base_rows}
    era = era_values(era_response)
    output = []
    for row in read_jsonl(input_path):
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        values = v5.union_values(base[key], era.get(key, [])) if key[1] == "awardWonBy" else base[key]
        output.append(prediction_row(row, values))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--responses-dir", type=Path, help="Directory containing v5 responses plus award_era.responses.jsonl")
    parser.add_argument("--input", type=Path, help="Subject/relation input; defaults to the official split file")
    parser.add_argument("--train", type=Path, help="Released-train demonstrations; defaults to the official train file")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = args.input.resolve() if args.input else ROOT / "official_release_20260808" / ("val.jsonl" if args.split == "validation" else "test.jsonl")
    train_path = args.train.resolve() if args.train else ROOT / "official_release_20260808" / "train.jsonl"
    archived = args.responses_dir.resolve() if args.responses_dir else None

    base_dir = output_dir / "base_v5"
    base_command = [sys.executable, str(ROOT / "scripts" / "run_fresh_muse_v5_pipeline.py"), "--split", args.split, "--output-dir", str(base_dir)]
    base_command.extend(["--input", str(input_path), "--train", str(train_path)])
    if archived:
        base_command.extend(["--responses-dir", str(archived)])
    run(base_command)
    base_predictions = base_dir / "predictions.jsonl"

    pack_dir = output_dir / "packs"
    response_dir = output_dir / "responses"
    pack_dir.mkdir(exist_ok=True)
    response_dir.mkdir(exist_ok=True)
    era_pack = pack_dir / "award_era.pack.jsonl"
    run([
        sys.executable, str(ROOT / "scripts" / "export_structured_relation_evidence_pack.py"),
        "--input", str(input_path), "--output", str(era_pack), "--relations", "awardWonBy",
        "--offset", "0", "--limit", "0", "--model", MODEL,
    ])
    era_response = response_dir / "award_era.responses.jsonl"
    if archived:
        source = archived / era_response.name
        if not source.exists():
            raise SystemExit(f"Missing archived response file: {source}")
        shutil.copyfile(source, era_response)
    else:
        v5.run_component(era_pack, era_response, 0.2, 1.0, 8192, 4)
    v4.validate_response_coverage(era_pack, era_response)

    predictions = output_dir / "predictions.jsonl"
    write_jsonl(predictions, assemble(input_path, read_jsonl(base_predictions), era_response))
    submission = output_dir / "submission.zip"
    v4.deterministic_zip(predictions, submission)
    validation = validate_rows(predictions, input_path)
    validate_zip(submission, predictions)
    validation["zip_valid"] = True
    (output_dir / "validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")

    report: dict[str, Any] = {
        "system_id": SYSTEM_ID, "split": args.split, "model": MODEL,
        "input": str(input_path), "input_sha256": sha256(input_path), "train_sha256": sha256(train_path),
        "rows": len(read_jsonl(predictions)), "predictions_sha256": sha256(predictions),
        "submission_zip_sha256": sha256(submission), "base_v5_report": str(base_dir / "reconstruction_report.json"),
        "award_era_pack_sha256": sha256(era_pack), "award_era_responses_sha256": sha256(era_response),
        "submission_validation": validation,
    }
    if args.split == "validation":
        report["metrics"] = evaluate_matching_predictions(read_jsonl(predictions), read_jsonl(input_path))
    (output_dir / "reconstruction_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
