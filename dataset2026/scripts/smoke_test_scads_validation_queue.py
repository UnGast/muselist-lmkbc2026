#!/usr/bin/env python3
"""Smoke tests for the guarded SCADS validation queue wrapper."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_scads_validation_queue.py"
EXPECTED_BASELINE = (
    "runs/api_smoke/mlx_qwen3_0p6b_20260626_ratio_drop_numeric_frequency_prune/"
    "hasArea_frequency_drop_17_keep_sole.jsonl"
)
EXPECTED_BASELINE_SHA256 = "41c30f6301524c8c2b19badf20ba3ced288130a120e661a6590041747ef09ac1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_queue_module():
    spec = importlib.util.spec_from_file_location("run_scads_validation_queue", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def expect_system_exit(fn, expected: str) -> str:
    try:
        fn()
    except SystemExit as exc:
        message = str(exc)
        if expected not in message:
            raise AssertionError(f"Expected {expected!r} in SystemExit message, got {message!r}") from exc
        return message
    raise AssertionError(f"Expected SystemExit containing {expected!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    queue = load_queue_module()
    checks: list[dict[str, object]] = []

    baseline = queue.BASELINE.relative_to(ROOT).as_posix()
    assert baseline == EXPECTED_BASELINE, baseline
    baseline_sha256 = sha256(queue.BASELINE)
    assert baseline_sha256 == EXPECTED_BASELINE_SHA256, baseline_sha256
    checks.append(
        {
            "name": "latest_highwater_baseline",
            "status": "passed",
            "baseline": baseline,
            "baseline_sha256": baseline_sha256,
        }
    )

    award_status = queue.validate_job(queue.JOBS["award"])
    assert award_status["request_count"] == 30
    assert award_status["remaining_responses"] >= 0
    assert "test" not in award_status["pack"].lower()
    checks.append(
        {
            "name": "validate_award_job",
            "status": "passed",
            "request_count": award_status["request_count"],
            "remaining_responses": award_status["remaining_responses"],
        }
    )

    institutional_status = queue.validate_job(queue.JOBS["award_institutional"])
    assert institutional_status["request_count"] == 40
    assert institutional_status["remaining_responses"] >= 0
    assert "test" not in institutional_status["pack"].lower()
    checks.append(
        {
            "name": "validate_award_institutional_job",
            "status": "passed",
            "request_count": institutional_status["request_count"],
            "remaining_responses": institutional_status["remaining_responses"],
        }
    )

    dry_run = queue.run_job(
        queue.JOBS["award"],
        execute=False,
        evaluate_existing=False,
        timeout=5,
        retries=0,
    )
    command_statuses = [command["status"] for command in dry_run["commands"]]
    assert command_statuses == ["dry_run", "dry_run"]
    checks.append(
        {
            "name": "dry_run_emits_endpoint_and_evaluator_commands",
            "status": "passed",
            "command_statuses": command_statuses,
        }
    )

    assert queue.selected_jobs("", ["border_hard_scout"]) == ["border_hard_direct", "border_hard_consensus"]
    assert queue.selected_jobs("", ["capacity_first"]) == ["capacity_context", "capacity_official"]
    assert queue.selected_jobs("", ["capacity_fewshot_recheck"]) == ["capacity_context_fewshot3"]
    assert queue.selected_jobs("", ["award_precision"]) == ["award", "award_institutional"]
    assert queue.selected_jobs("", ["capacity_precision_recall"]) == ["capacity_precision_recall"]
    assert queue.selected_jobs("", ["capacity_hard_scout"]) == ["capacity_hard_precision_recall", "capacity_hard_official"]
    assert queue.selected_jobs("", ["capacity_choice_recheck"]) == ["capacity_choice"]
    assert queue.selected_jobs("", ["area_full_recheck"]) == ["area_full"]
    assert queue.selected_jobs("", ["area_single_s3_recheck"]) == ["area_single_s3_recheck"]
    assert queue.selected_jobs("", ["area_precision_recall"]) == ["area_precision_recall"]
    assert queue.selected_jobs("", ["area_hard_scout"]) == ["area_hard_precision_recall", "area_hard_single"]
    assert queue.selected_jobs("", ["death_precision_recall"]) == ["death_precision_recall"]
    assert queue.selected_jobs("", ["death_place_recall_recheck"]) == ["death_place_recall_fewshot2"]
    assert queue.selected_jobs("", ["death_hard_scout"]) == [
        "death_hard_precision_recall",
        "death_hard_strict",
        "death_hard_place_recall",
    ]
    assert queue.selected_jobs("", ["stock_hard_scout"]) == ["stock_hard_direct", "stock_hard_nullable"]
    assert queue.selected_jobs("", ["cheap_weak_relation_scout", "death_recall"]) == ["award", "area", "death"]
    assert queue.selected_jobs("award,award,area", []) == ["award", "area"]
    checks.append({"name": "phase_selection", "status": "passed"})

    with tempfile.TemporaryDirectory(prefix="lmkbc_queue_smoke_") as tmp_dir:
        tmp = Path(tmp_dir)
        bad_pack = tmp / "bad_test.pack.jsonl"
        bad_manifest = bad_pack.with_suffix(".manifest.json")
        bad_responses = tmp / "bad.responses.jsonl"
        bad_pack.write_text(
            json.dumps(
                {
                    "request_id": "bad-1",
                    "messages": [{"role": "user", "content": "validation guard smoke"}],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        bad_manifest.write_text(
            json.dumps(
                {
                    "input": "data/test.jsonl",
                    "output": str(bad_pack),
                    "model": "google/gemma-4-31B-it",
                    "request_count": 1,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        bad_job = queue.QueueJob(
            name="bad",
            pack=bad_pack,
            responses=bad_responses,
            evaluator=[],
            request_count=1,
            reason="synthetic guard check",
        )
        message = expect_system_exit(lambda: queue.validate_job(bad_job), "Refusing to run non-validation pack")
        checks.append({"name": "rejects_test_pack", "status": "passed", "message": message})

        env = os.environ.copy()
        for key in ("LMKBC_API_BASE", "LMKBC_API_KEY", "LMKBC_MODEL", "SCADS_API_BASE", "SCADS_API_KEY", "SCADSAI_API_KEY"):
            env.pop(key, None)
        report = tmp / "execute_missing_endpoint_report.json"
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--execute",
                "--jobs",
                "award",
                "--report",
                str(report),
            ],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert completed.returncode != 0
        combined = completed.stdout + completed.stderr
        assert "Set LMKBC_API_BASE/LMKBC_API_KEY, or set SCADS_API_KEY/SCADSAI_API_KEY before using --execute." in combined
        assert not report.exists()
        checks.append(
            {
                "name": "execute_requires_endpoint",
                "status": "passed",
                "returncode": completed.returncode,
            }
        )

        phase_report = tmp / "capacity_phase_dry_run_report.json"
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--phase",
                "capacity_first",
                "--report",
                str(phase_report),
            ],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        phase_data = json.loads(phase_report.read_text(encoding="utf-8"))
        assert phase_data["selected_phases"] == ["capacity_first"]
        assert [job["name"] for job in phase_data["jobs"]] == ["capacity_context", "capacity_official"]
        assert all(job["remaining_responses"] == job["request_count"] for job in phase_data["jobs"])
        checks.append({"name": "capacity_phase_dry_run", "status": "passed"})

    report = {"goal": "smoke test guarded SCADS validation queue", "checks": checks}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        report["output"] = str(args.output)
        report["output_sha256"] = sha256(args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
