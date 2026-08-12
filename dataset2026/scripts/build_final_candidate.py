#!/usr/bin/env python3
"""Rebuild and package the frozen LM-KBC final candidate from saved responses."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

from validate_final_candidate import validate_rows, validate_zip


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "test.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "final_candidate"
ARCHIVE_ROOT = ROOT / "reproduction" / "final_candidate" / "archived"
EXPECTED_TEST_SHA256 = "849f565d6fcf53f60b74e53503d1ac119933e823f191030b34befe0df044fc1f"

SAVED_ARTIFACTS = [
    "runs/submission_packs/test_qwen8b_borders_definition.jsonl",
    "runs/submission_packs/test_qwen8b_borders_definition.manifest.json",
    "runs/submission_packs/test_qwen8b_borders_definition.responses.jsonl",
    "runs/submission_packs/test_qwen8b_stock_definition.jsonl",
    "runs/submission_packs/test_qwen8b_stock_definition.manifest.json",
    "runs/submission_packs/test_qwen8b_stock_definition.responses.jsonl",
    "runs/submission_packs/test_qwen8b_stock_abstain.jsonl",
    "runs/submission_packs/test_qwen8b_stock_abstain.manifest.json",
    "runs/submission_packs/test_qwen8b_stock_abstain.responses.jsonl",
    "runs/submission_packs/test_qwen14b_stock_definition.jsonl",
    "runs/submission_packs/test_qwen14b_stock_definition.manifest.json",
    "runs/submission_packs/test_qwen14b_stock_definition.responses.jsonl",
    "runs/submission_packs/test_qwen8b_area_description.jsonl",
    "runs/submission_packs/test_qwen8b_area_description.manifest.json",
    "runs/submission_packs/test_qwen8b_area_description.responses.jsonl",
    "runs/submission_packs/test_qwen14b_area_description.jsonl",
    "runs/submission_packs/test_qwen14b_area_description.manifest.json",
    "runs/submission_packs/test_qwen14b_area_description.responses.jsonl",
    "runs/submission_packs/test_qwen4b_capacity_definition.jsonl",
    "runs/submission_packs/test_qwen4b_capacity_definition.manifest.json",
    "runs/submission_packs/test_qwen4b_capacity_definition.responses.jsonl",
    "runs/submission_packs/test_qwen4b_deathcity_abstain_s5.jsonl",
    "runs/submission_packs/test_qwen4b_deathcity_abstain_s5.manifest.json",
    "runs/submission_packs/test_qwen4b_deathcity_abstain_s5.responses.jsonl",
    "runs/submission_packs/test_qwen8b_deathcity_abstain_s5.jsonl",
    "runs/submission_packs/test_qwen8b_deathcity_abstain_s5.manifest.json",
    "runs/submission_packs/test_qwen8b_deathcity_abstain_s5.responses.jsonl",
    "runs/submission_packs/test_qwen4b_awards_decompose_s5.jsonl",
    "runs/submission_packs/test_qwen4b_awards_decompose_s5.manifest.json",
    "runs/submission_packs/test_qwen4b_awards_decompose_s5.responses.jsonl",
    "runs/submission_packs/test_qwen8b_awards_concise.jsonl",
    "runs/submission_packs/test_qwen8b_awards_concise.manifest.json",
    "runs/submission_packs/test_qwen8b_awards_concise.responses.jsonl",
    "runs/submission_packs/test_qwen8b_awards_direct.jsonl",
    "runs/submission_packs/test_qwen8b_awards_direct.manifest.json",
    "runs/submission_packs/test_qwen8b_awards_direct.responses.jsonl",
    "runs/submission_packs/test_qwen14b_awards_concise_s3.jsonl",
    "runs/submission_packs/test_qwen14b_awards_concise_s3.manifest.json",
    "runs/submission_packs/test_qwen14b_awards_concise_s3.responses.jsonl",
    "runs/verification_packs/test_overlong_borders.verify.jsonl",
    "runs/verification_packs/test_overlong_borders.verify.manifest.json",
    "runs/verification_packs/test_overlong_borders.verify.responses.jsonl",
    "runs/verification_packs/test_deathcity_8b_fallback_added.verify.jsonl",
    "runs/verification_packs/test_deathcity_8b_fallback_added.verify.manifest.json",
    "runs/verification_packs/test_deathcity_8b_fallback_added.verify.responses.jsonl",
]

CODE_ARTIFACTS = [
    "data/test.jsonl",
    "data/train.jsonl",
    "evaluate.py",
    "scripts/augment_borders_from_train.py",
    "scripts/build_final_candidate.py",
    "scripts/build_submission.py",
    "scripts/clean_predictions.py",
    "scripts/combine_predictions.py",
    "scripts/expand_numeric_predictions.py",
    "scripts/export_current_best_test_packs.py",
    "scripts/export_prompt_pack.py",
    "scripts/export_verification_pack.py",
    "scripts/filter_to_train_vocab.py",
    "scripts/filter_verified_candidates.py",
    "scripts/import_responses.py",
    "scripts/lmkbc_utils.py",
    "scripts/merge_predictions.py",
    "scripts/nearest_train_baseline.py",
    "scripts/prepare_submission_components.py",
    "scripts/prune_award_artifacts.py",
    "scripts/run_chat_experiment.py",
    "scripts/run_mlx_prompt_pack.py",
    "scripts/truncate_predictions.py",
    "scripts/validate_final_candidate.py",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str]) -> None:
    print("+ " + " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def deterministic_zip(predictions: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    info = zipfile.ZipInfo("predictions.jsonl", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    info.create_system = 3
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(info, predictions.read_bytes())


def hashes(paths: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in paths:
        path = ROOT / relative
        if not path.exists():
            raise FileNotFoundError(f"required reproduction artifact is missing: {relative}")
        result[relative] = sha256(path)
    return result


def materialize_archived_artifacts(paths: list[str]) -> None:
    """Restore ignored run artifacts from the tracked reproduction bundle."""
    for relative in paths:
        target = ROOT / relative
        if target.exists():
            continue
        source = ARCHIVE_ROOT / relative
        if not source.exists():
            raise FileNotFoundError(
                f"required artifact is absent from both the run tree and bundle: {relative}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--allow-different-input",
        action="store_true",
        help="Allow a different unlabeled input; archived responses must still match its rows.",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_hash = sha256(input_path)
    if not args.allow_different_input and input_hash != EXPECTED_TEST_SHA256:
        raise SystemExit(
            f"input SHA-256 {input_hash} is not the frozen official test input "
            f"{EXPECTED_TEST_SHA256}"
        )

    raw_predictions = output_dir / "predictions.before_surface_repair.jsonl"
    predictions = output_dir / "predictions.jsonl"
    submission_zip = output_dir / "submission.zip"
    validation_report = output_dir / "validation_report.json"
    manifest_path = output_dir / "manifest.json"

    materialize_archived_artifacts(SAVED_ARTIFACTS)
    saved_hashes = hashes(SAVED_ARTIFACTS)
    code_hashes = hashes(CODE_ARTIFACTS)
    run([
        sys.executable,
        str(ROOT / "scripts" / "prepare_submission_components.py"),
        "--build",
        "--output",
        str(raw_predictions),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "prune_award_artifacts.py"),
        str(raw_predictions),
        "--gold",
        str(ROOT / "data" / "hidden_test_gold_not_available.jsonl"),
        "--expand-json-object-entities",
        "--output",
        str(predictions),
    ])

    report = validate_rows(predictions, input_path)
    deterministic_zip(predictions, submission_zip)
    validate_zip(submission_zip, predictions)
    report["zip_valid"] = True
    validation_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    manifest: dict[str, Any] = {
        "system_id": "lmkbc2026-final-qwen26b-archived-responses-v1",
        "build_mode": "deterministic reconstruction from archived model responses",
        "input": {"path": str(input_path), "sha256": input_hash},
        "models": [
            {
                "id": "mlx-community/Qwen3-4B-4bit",
                "revision": "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
                "counted_parameters_billions": 4,
            },
            {
                "id": "mlx-community/Qwen3-8B-4bit",
                "revision": "545dc4251c05440727734bcd94334791f6ab0192",
                "counted_parameters_billions": 8,
            },
            {
                "id": "mlx-community/Qwen3-14B-4bit",
                "revision": "a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4",
                "counted_parameters_billions": 14,
            },
        ],
        "summed_counted_parameters_billions": 26,
        "saved_artifact_sha256": saved_hashes,
        "code_sha256": code_hashes,
        "outputs": {
            "predictions_before_surface_repair": {
                "path": str(raw_predictions),
                "sha256": sha256(raw_predictions),
            },
            "predictions": {"path": str(predictions), "sha256": sha256(predictions)},
            "submission_zip": {"path": str(submission_zip), "sha256": sha256(submission_zip)},
            "validation_report": {
                "path": str(validation_report),
                "sha256": sha256(validation_report),
            },
        },
        "validation": report,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Final predictions: {predictions} ({sha256(predictions)})")
    print(f"Submission ZIP: {submission_zip} ({sha256(submission_zip)})")
    print(f"Manifest: {manifest_path} ({sha256(manifest_path)})")


if __name__ == "__main__":
    main()
