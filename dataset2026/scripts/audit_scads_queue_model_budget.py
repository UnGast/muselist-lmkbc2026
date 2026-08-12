#!/usr/bin/env python3
"""Audit model-budget and validation-scope guardrails for a SCADS queue dry run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


KNOWN_MODELS = {
    "google/gemma-4-31B-it": {
        "parameters_b": 31.0,
        "open_weight": True,
        "note": "Queued SCADS Gemma model used as the sole hosted inference model.",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def has_hidden_or_test_path(value: Any) -> bool:
    if isinstance(value, str):
        lowered = value.lower()
        return any(marker in lowered for marker in ["/test", "test.jsonl", "hidden", "submission"])
    if isinstance(value, list):
        return any(has_hidden_or_test_path(item) for item in value)
    if isinstance(value, dict):
        return any(has_hidden_or_test_path(item) for item in value.values())
    return False


def is_endpoint_command(command: list[Any]) -> bool:
    return any(str(token).endswith("run_openai_prompt_pack.py") for token in command)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dry_run_report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-parameters-b", type=float, default=32.0)
    args = parser.parse_args()

    report = json.loads(args.dry_run_report.read_text(encoding="utf-8"))
    failures: list[str] = []
    jobs_out = []
    models: dict[str, dict[str, Any]] = {}
    total_remaining = 0

    if report.get("execute") is not False:
        failures.append("dry-run report was not generated with execute=false")

    for job in report.get("jobs", []):
        manifest = job.get("manifest") or {}
        model = manifest.get("model") or ""
        model_info = KNOWN_MODELS.get(model)
        if model_info is None:
            failures.append(f"{job.get('name')}: unknown or unaudited model {model!r}")
            model_info = {"parameters_b": None, "open_weight": False, "note": "unknown"}
        else:
            if not model_info["open_weight"]:
                failures.append(f"{job.get('name')}: model is not marked open-weight: {model}")
            if float(model_info["parameters_b"]) > args.max_parameters_b:
                failures.append(f"{job.get('name')}: model exceeds parameter cap: {model}")
            models[model] = model_info

        if has_hidden_or_test_path(job.get("pack")) or has_hidden_or_test_path(manifest.get("input")):
            failures.append(f"{job.get('name')}: pack/input path looks hidden/test/submission-like")
        if manifest.get("input") and "val" not in str(manifest.get("input")).lower():
            failures.append(f"{job.get('name')}: manifest input is not obviously validation-scoped")
        for command in job.get("commands", []):
            if command.get("status") != "dry_run":
                failures.append(f"{job.get('name')}: non-dry-run command status {command.get('status')!r}")
            if has_hidden_or_test_path(command.get("command")):
                failures.append(f"{job.get('name')}: command contains hidden/test/submission-looking path")
            command_tokens = command.get("command") or []
            if is_endpoint_command(command_tokens) and "--disable-fallbacks" not in command_tokens:
                failures.append(f"{job.get('name')}: endpoint command does not disable provider fallbacks")

        remaining = int(job.get("remaining_responses") or 0)
        total_remaining += remaining
        jobs_out.append(
            {
                "name": job.get("name"),
                "model": model,
                "parameters_b": model_info.get("parameters_b"),
                "open_weight": model_info.get("open_weight"),
                "input": manifest.get("input"),
                "request_count": job.get("request_count"),
                "remaining_responses": remaining,
            }
        )

    total_parameters_b = sum(float(info["parameters_b"]) for info in models.values() if info.get("parameters_b") is not None)
    if total_parameters_b > args.max_parameters_b:
        failures.append(f"unique queued inference model parameters exceed cap: {total_parameters_b}")

    audit = {
        "dry_run_report": str(args.dry_run_report),
        "dry_run_report_sha256": sha256(args.dry_run_report),
        "known_constraint_checked": {
            "open_weight_models_only": True,
            "max_neural_parameters_b_at_inference": args.max_parameters_b,
            "validation_only_inputs": True,
            "dry_run_only": True,
            "provider_fallbacks_disabled": True,
        },
        "passed": not failures,
        "failures": failures,
        "unique_models": models,
        "unique_model_parameter_sum_b": total_parameters_b,
        "queued_jobs": len(jobs_out),
        "total_remaining_validation_requests": total_remaining,
        "jobs": jobs_out,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output), "passed": audit["passed"], "failures": failures}, indent=2))


if __name__ == "__main__":
    main()
