#!/usr/bin/env python3
"""Run the frozen Qwen method from fresh inference in an isolated workspace."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_predictions, read_jsonl, write_jsonl
from validate_final_candidate import validate_rows, validate_zip


ROOT = Path(__file__).resolve().parents[1]
FRESH_ROOT = ROOT / "runs" / "fresh_inference"
FROZEN_PREDICTIONS = ROOT / "runs" / "final_candidate" / "predictions.jsonl"
MODEL_REVISIONS = {
    "mlx-community/Qwen3-4B-4bit": "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
    "mlx-community/Qwen3-8B-4bit": "545dc4251c05440727734bcd94334791f6ab0192",
    "mlx-community/Qwen3-14B-4bit": "a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4",
}
INFERENCE_SEED = 20260805
PACK_NAMES = [
    "test_qwen8b_borders_definition",
    "test_qwen8b_stock_definition",
    "test_qwen8b_stock_abstain",
    "test_qwen14b_stock_definition",
    "test_qwen8b_area_description",
    "test_qwen14b_area_description",
    "test_qwen4b_capacity_definition",
    "test_qwen4b_deathcity_abstain_s5",
    "test_qwen8b_deathcity_abstain_s5",
    "test_qwen4b_awards_decompose_s5",
    "test_qwen8b_awards_concise",
    "test_qwen8b_awards_direct",
    "test_qwen14b_awards_concise_s3",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_provenance() -> dict[str, Any]:
    packages = {}
    for name in ("mlx", "mlx-lm", "transformers", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
    }


def inference_artifact_inventory(workspace: Path) -> dict[str, dict[str, Any]]:
    inventory = {}
    for directory in ("submission_packs", "verification_packs"):
        root = workspace / "runs" / directory
        if not root.exists():
            continue
        for path in sorted(candidate for candidate in root.iterdir() if candidate.is_file()):
            relative = str(path.relative_to(workspace))
            inventory[relative] = {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            if path.suffix == ".jsonl":
                with path.open(encoding="utf-8") as handle:
                    inventory[relative]["lines"] = sum(1 for _ in handle)
    return inventory


def deterministic_zip(predictions: Path, output: Path) -> None:
    info = zipfile.ZipInfo("predictions.jsonl", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    info.create_system = 3
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(info, predictions.read_bytes())


def ensure_safe_run_dir(run_dir: Path, resume: bool) -> None:
    resolved_root = FRESH_ROOT.resolve()
    resolved_run = run_dir.resolve()
    if resolved_run == resolved_root or resolved_root not in resolved_run.parents:
        raise SystemExit(f"--run-dir must be a child of {resolved_root}")
    if run_dir.is_symlink():
        raise SystemExit("--run-dir must not be a symbolic link")
    if run_dir.exists() and not resume:
        raise SystemExit(f"run directory already exists; use --resume: {run_dir}")


def prepare_workspace(run_dir: Path, input_path: Path, resume: bool) -> Path:
    workspace = run_dir / "workspace"
    if workspace.exists():
        if not resume:
            raise SystemExit(f"isolated workspace already exists: {workspace}")
        shutil.copytree(ROOT / "scripts", workspace / "scripts", dirs_exist_ok=True)
        if not (workspace / "prompt_templates").exists():
            shutil.copytree(ROOT / "prompt_templates", workspace / "prompt_templates")
        return workspace

    (workspace / "data").mkdir(parents=True)
    shutil.copytree(ROOT / "scripts", workspace / "scripts")
    shutil.copytree(ROOT / "prompt_templates", workspace / "prompt_templates")
    shutil.copy2(ROOT / "evaluate.py", workspace / "evaluate.py")
    shutil.copy2(ROOT / "data" / "train.jsonl", workspace / "data" / "train.jsonl")
    input_rows = [{**row, "ObjectEntities": []} for row in read_jsonl(input_path)]
    write_jsonl(workspace / "data" / "test.jsonl", input_rows)
    return workspace


def write_or_validate_run_config(run_dir: Path, input_path: Path, gold_path: Path | None, resume: bool) -> None:
    config_path = run_dir / "run_config.json"
    config = {
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "gold": str(gold_path) if gold_path else None,
        "gold_sha256": sha256(gold_path) if gold_path else None,
        "models": MODEL_REVISIONS,
        "backend": "mlx",
        "inference_seed": INFERENCE_SEED,
    }
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise SystemExit(f"--resume configuration differs from {config_path}")
        return
    if resume and any(run_dir.iterdir()):
        raise SystemExit(f"cannot resume a run without its configuration record: {run_dir}")
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(command: list[str], cwd: Path, command_log: Path) -> None:
    record = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cwd": str(cwd), "command": command}
    with command_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_generator_packs(workspace: Path, python: str, resume: bool, command_log: Path) -> None:
    pack_dir = workspace / "runs" / "submission_packs"
    run([python, "scripts/export_current_best_test_packs.py", "--output-dir", str(pack_dir)], workspace, command_log)
    for name in PACK_NAMES:
        pack = pack_dir / f"{name}.jsonl"
        response = pack_dir / f"{name}.responses.jsonl"
        manifest = load_manifest(pack.with_suffix(".manifest.json"))
        model = str(manifest["model"])
        command = [
            python,
            "scripts/run_mlx_prompt_pack.py",
            str(pack),
            "--model",
            model,
            "--revision",
            MODEL_REVISIONS[model],
            "--output",
            str(response),
            "--seed",
            str(INFERENCE_SEED),
        ]
        if resume:
            command.append("--resume")
        run(command, workspace, command_log)


def select_verifier_candidates(workspace: Path) -> tuple[Path, Path]:
    component_dir = workspace / "runs" / "submission_components"
    verification_dir = workspace / "runs" / "verification_candidates"
    verification_dir.mkdir(parents=True, exist_ok=True)

    border_source = component_dir / "borders_released_vocab_symmetry_train_reverse.jsonl"
    border_rows = [
        row for row in read_jsonl(border_source)
        if row["Relation"] == "countryLandBordersCountry" and len(row.get("ObjectEntities", [])) > 20
    ]
    border_candidates = verification_dir / "test_overlong_borders.jsonl"
    write_jsonl(border_candidates, border_rows)

    base_rows = {
        (row["SubjectEntity"], row["Relation"]): row
        for row in read_jsonl(component_dir / "deathcity_4b_strict_train_vocab.jsonl")
    }
    added_rows = []
    for row in read_jsonl(component_dir / "deathcity_4b_strict_train_vocab_fallback_8b_t04.jsonl"):
        if row["Relation"] != "personHasCityOfDeath":
            continue
        key = (row["SubjectEntity"], row["Relation"])
        prior = set(base_rows.get(key, {}).get("ObjectEntities", []))
        added = [value for value in row.get("ObjectEntities", []) if value not in prior]
        if added:
            added_rows.append({**row, "ObjectEntities": added})
    death_candidates = verification_dir / "test_deathcity_8b_fallback_added.jsonl"
    write_jsonl(death_candidates, added_rows)
    return border_candidates, death_candidates


def run_verifier(
    workspace: Path,
    python: str,
    candidates: Path,
    output_stem: str,
    resume: bool,
    command_log: Path,
) -> None:
    pack_dir = workspace / "runs" / "verification_packs"
    pack_dir.mkdir(parents=True, exist_ok=True)
    pack = pack_dir / f"{output_stem}.verify.jsonl"
    response = pack_dir / f"{output_stem}.verify.responses.jsonl"
    run([
        python,
        "scripts/export_verification_pack.py",
        str(candidates),
        "--output",
        str(pack),
        "--model",
        "mlx-community/Qwen3-8B-4bit",
        "--temperature",
        "0",
        "--max-tokens",
        "64",
    ], workspace, command_log)
    if not read_jsonl(pack):
        response.write_text("", encoding="utf-8")
        return
    command = [
        python,
        "scripts/run_mlx_prompt_pack.py",
        str(pack),
        "--model",
        "mlx-community/Qwen3-8B-4bit",
        "--revision",
        MODEL_REVISIONS["mlx-community/Qwen3-8B-4bit"],
        "--output",
        str(response),
        "--seed",
        str(INFERENCE_SEED),
    ]
    if resume:
        command.append("--resume")
    run(command, workspace, command_log)


def score(predictions: Path, gold: Path) -> dict[str, Any]:
    return evaluate_predictions(read_jsonl(predictions), read_jsonl(gold))


def compare_predictions(left: Path, right: Path) -> dict[str, Any]:
    left_rows = read_jsonl(left)
    right_rows = read_jsonl(right)
    right_map = {(row["SubjectEntity"], row["Relation"]): row.get("ObjectEntities", []) for row in right_rows}
    matched = 0
    comparable = 0
    changed = []
    for row in left_rows:
        key = (row["SubjectEntity"], row["Relation"])
        if key not in right_map:
            continue
        comparable += 1
        current = row.get("ObjectEntities", [])
        previous = right_map[key]
        if current == previous:
            matched += 1
        else:
            changed.append({"SubjectEntity": key[0], "Relation": key[1], "fresh": current, "frozen": previous})
    return {
        "comparable_rows": comparable,
        "exact_row_matches": matched,
        "exact_row_match_rate": matched / comparable if comparable else None,
        "changed_row_count": len(changed),
        "changed_rows": changed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Unlabeled inference input JSONL")
    parser.add_argument("--run-dir", type=Path, required=True, help="New child directory under runs/fresh_inference")
    parser.add_argument("--gold", type=Path, help="Optional local gold file used only after predictions are built")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    input_path = args.input.resolve()
    run_dir = args.run_dir.resolve()
    gold_path = args.gold.resolve() if args.gold else None
    ensure_safe_run_dir(run_dir, args.resume)
    if not input_path.exists():
        raise SystemExit(f"input does not exist: {input_path}")
    if gold_path and not gold_path.exists():
        raise SystemExit(f"gold does not exist: {gold_path}")

    if args.dry_run:
        print(json.dumps({
            "input": str(input_path),
            "input_sha256": sha256(input_path),
            "run_dir": str(run_dir),
            "gold": str(gold_path) if gold_path else None,
            "models": MODEL_REVISIONS,
            "generator_pack_count": len(PACK_NAMES),
            "isolated": True,
        }, indent=2))
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    write_or_validate_run_config(run_dir, input_path, gold_path, args.resume)
    command_log = run_dir / "commands.jsonl"
    workspace = prepare_workspace(run_dir, input_path, args.resume)
    python = sys.executable
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    run_generator_packs(workspace, python, args.resume, command_log)
    provisional = workspace / "runs" / "fresh_final" / "predictions.provisional.jsonl"
    provisional.parent.mkdir(parents=True, exist_ok=True)
    run([python, "scripts/prepare_submission_components.py", "--build", "--output", str(provisional)], workspace, command_log)
    border_candidates, death_candidates = select_verifier_candidates(workspace)
    run_verifier(workspace, python, border_candidates, "test_overlong_borders", args.resume, command_log)
    run_verifier(workspace, python, death_candidates, "test_deathcity_8b_fallback_added", args.resume, command_log)

    raw_predictions = run_dir / "predictions.before_surface_repair.jsonl"
    predictions = run_dir / "predictions.jsonl"
    submission_zip = run_dir / "submission.zip"
    run([python, "scripts/prepare_submission_components.py", "--build", "--output", str(raw_predictions)], workspace, command_log)
    run([
        python,
        "scripts/prune_award_artifacts.py",
        str(raw_predictions),
        "--gold",
        str(workspace / "data" / "hidden_test_gold_not_available.jsonl"),
        "--expand-json-object-entities",
        "--output",
        str(predictions),
    ], workspace, command_log)

    validation = validate_rows(predictions, input_path)
    deterministic_zip(predictions, submission_zip)
    validate_zip(submission_zip, predictions)
    validation["zip_valid"] = True
    (run_dir / "validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")

    report: dict[str, Any] = {
        "system_id": "lmkbc2026-final-qwen26b-fresh-inference-audit-v1",
        "build_mode": "fresh inference in isolated workspace",
        "input": {"path": str(input_path), "sha256": sha256(input_path)},
        "gold": str(gold_path) if gold_path else None,
        "models": MODEL_REVISIONS,
        "inference_seed": INFERENCE_SEED,
        "runtime": runtime_provenance(),
        "inference_artifacts": inference_artifact_inventory(workspace),
        "outputs": {
            "predictions": {"path": str(predictions), "sha256": sha256(predictions)},
            "submission_zip": {"path": str(submission_zip), "sha256": sha256(submission_zip)},
        },
        "structural_validation": validation,
        "verifier_candidate_counts": {
            "borders": sum(len(row.get("ObjectEntities", [])) for row in read_jsonl(border_candidates)),
            "death_city": sum(len(row.get("ObjectEntities", [])) for row in read_jsonl(death_candidates)),
        },
    }
    if gold_path:
        report["score"] = score(predictions, gold_path)
    if FROZEN_PREDICTIONS.exists():
        comparison = compare_predictions(predictions, FROZEN_PREDICTIONS)
        changes_path = run_dir / "against_frozen.changes.json"
        changes_path.write_text(json.dumps(comparison.pop("changed_rows"), indent=2, ensure_ascii=False) + "\n")
        comparison["changed_rows_path"] = str(changes_path)
        report["against_frozen"] = comparison
    report_path = run_dir / "fresh_inference_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
