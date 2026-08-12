#!/usr/bin/env python3
"""Run or reconstruct the promoted Muse Glimmer v8 LM-KBC pipeline."""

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
from evaluate_capacity_reasoning_candidates import ranked_alternatives
from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    normalize_string,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)
from validate_final_candidate import validate_rows, validate_zip


ROOT = Path(__file__).resolve().parents[1]
MODEL = "meta/muse-glimmer-30b"
SYSTEM_ID = "lmkbc2026-muse-glimmer30b-august-v8-capacity-self-adjudication"
RELATION = "hasCapacity"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def reasoning_candidates(path: Path) -> list[dict[str, Any]]:
    """Return direct answer plus the top distinct reasoning mention per capacity row."""
    result = []
    for row in read_jsonl(path):
        if row.get("Relation") != RELATION:
            continue
        direct = parse_numeric_candidates(final_answer_segment(raw_content(row)))[:1]
        alternatives = ranked_alternatives(str(row.get("reasoning") or ""), direct)
        values = direct + alternatives[:1]
        result.append(prediction_row(row, values))
    return result


def strict_choice_values(
    candidate_rows: list[dict[str, Any]], response_path: Path
) -> dict[tuple[str, str], list[str]]:
    candidates = {
        (str(row["SubjectEntity"]), str(row["Relation"])): canonical_objects(row)
        for row in candidate_rows
    }
    result: dict[tuple[str, str], list[str]] = {}
    for row in read_jsonl(response_path):
        key = str(row["SubjectEntity"]), str(row["Relation"])
        listed = candidates.get(key, [])
        lookup = {normalize_string(value): value for value in listed}
        parsed = parse_object_list(raw_content(row))
        matched = []
        for value in parsed:
            candidate = lookup.get(normalize_string(str(value)))
            if candidate is not None and candidate not in matched:
                matched.append(candidate)
        # The frozen policy accepts exactly one listed value; all other outputs abstain.
        result[key] = matched if len(matched) == 1 else []
    return result


def assemble(
    input_path: Path,
    base_rows: list[dict[str, Any]],
    choices: dict[tuple[str, str], list[str]],
) -> list[dict[str, Any]]:
    base = {
        (str(row["SubjectEntity"]), str(row["Relation"])): canonical_objects(row)
        for row in base_rows
    }
    output = []
    for row in read_jsonl(input_path):
        key = str(row["SubjectEntity"]), str(row["Relation"])
        values = choices.get(key) or base[key]
        output.append(prediction_row(row, values))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--responses-dir",
        type=Path,
        help="Directory containing all v7 responses plus capacity_self_choice.responses.jsonl",
    )
    parser.add_argument("--input", type=Path, help="Subject/relation input; defaults to the official split file")
    parser.add_argument("--train", type=Path, help="Released-train demonstrations; defaults to the official train file")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = args.input.resolve() if args.input else ROOT / "official_release_20260808" / ("val.jsonl" if args.split == "validation" else "test.jsonl")
    train_path = args.train.resolve() if args.train else ROOT / "official_release_20260808" / "train.jsonl"
    archived = args.responses_dir.resolve() if args.responses_dir else None

    base_dir = output_dir / "base_v7"
    base_command = [
        sys.executable,
        str(ROOT / "scripts" / "run_fresh_muse_v7_pipeline.py"),
        "--split", args.split,
        "--output-dir", str(base_dir),
        "--input", str(input_path),
        "--train", str(train_path),
    ]
    if archived:
        base_command.extend(["--responses-dir", str(archived)])
    run(base_command)
    base_predictions = base_dir / "predictions.jsonl"

    nonaward_response = (
        archived / "nonaward.responses.jsonl"
        if archived
        else base_dir / "base_v6" / "base_v5" / "responses" / "nonaward.responses.jsonl"
    )
    if not nonaward_response.exists():
        raise SystemExit(f"Missing direct Muse response file: {nonaward_response}")

    pack_dir = output_dir / "packs"
    response_dir = output_dir / "responses"
    component_dir = output_dir / "components"
    pack_dir.mkdir(exist_ok=True)
    response_dir.mkdir(exist_ok=True)
    component_dir.mkdir(exist_ok=True)

    candidates_path = component_dir / "capacity_reasoning_candidates.jsonl"
    candidates = reasoning_candidates(nonaward_response)
    write_jsonl(candidates_path, candidates)
    choice_pack = pack_dir / "capacity_self_choice.pack.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "export_capacity_choice_pack.py"),
        "--input", str(input_path),
        "--baseline", str(candidates_path),
        "--output", str(choice_pack),
        "--min-candidates", "2",
        "--samples", "1",
        "--model", MODEL,
        "--temperature", "0",
        "--max-tokens", "512",
    ])

    choice_response = response_dir / "capacity_self_choice.responses.jsonl"
    if archived:
        source = archived / choice_response.name
        if not source.exists():
            raise SystemExit(f"Missing archived response file: {source}")
        shutil.copyfile(source, choice_response)
    else:
        v5.run_component(choice_pack, choice_response, 0.0, 1.0, 512, 10)
    response_audit = v4.validate_response_coverage(choice_pack, choice_response)

    selected_rows = read_jsonl(choice_pack.with_suffix(".source_rows.jsonl"))
    choices = strict_choice_values(selected_rows, choice_response)
    chosen_path = component_dir / "capacity_self_choice.predictions.jsonl"
    write_jsonl(
        chosen_path,
        [prediction_row(row, choices.get((str(row["SubjectEntity"]), RELATION), [])) for row in selected_rows],
    )

    base_rows = read_jsonl(base_predictions)
    rows = assemble(input_path, base_rows, choices)
    predictions = output_dir / "predictions.jsonl"
    write_jsonl(predictions, rows)
    submission = output_dir / "submission.zip"
    v4.deterministic_zip(predictions, submission)
    validation = validate_rows(predictions, input_path)
    validate_zip(submission, predictions)
    validation["zip_valid"] = True
    (output_dir / "validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")

    changed = sum(
        canonical_objects(before) != canonical_objects(after)
        for before, after in zip(base_rows, rows, strict=True)
    )
    report: dict[str, Any] = {
        "system_id": SYSTEM_ID,
        "split": args.split,
        "model": MODEL,
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "train_sha256": sha256(train_path),
        "rows": len(rows),
        "predictions_sha256": sha256(predictions),
        "submission_zip_sha256": sha256(submission),
        "base_v7_report": str(base_dir / "reconstruction_report.json"),
        "direct_nonaward_responses_sha256": sha256(nonaward_response),
        "capacity_candidates_sha256": sha256(candidates_path),
        "capacity_choice_pack_sha256": sha256(choice_pack),
        "capacity_choice_responses_sha256": sha256(choice_response),
        "capacity_choice_component_sha256": sha256(chosen_path),
        "capacity_choice_eligible_rows": len(selected_rows),
        "capacity_choice_changed_rows": changed,
        "response_audit": response_audit,
        "frozen_policy": "fallback_nonempty_strict_single_listed_candidate",
        "submission_validation": validation,
    }
    if args.split == "validation":
        report["metrics"] = evaluate_matching_predictions(rows, read_jsonl(input_path))
    (output_dir / "reconstruction_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
