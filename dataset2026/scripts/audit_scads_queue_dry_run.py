#!/usr/bin/env python3
"""Audit a SCADS validation queue dry-run report for guardrail regressions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED_BASELINE = (
    "runs/api_smoke/mlx_qwen3_0p6b_20260626_qwen_highwater_expanded_ratio_prune/"
    "rank1_hasCapacity_2p985075_larger_tol0p001.jsonl"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contains_forbidden_path(value: Any) -> bool:
    if isinstance(value, str):
        lowered = value.lower()
        return "data/test.jsonl" in lowered or "_test_" in lowered or "/test_" in lowered
    if isinstance(value, list):
        return any(contains_forbidden_path(item) for item in value)
    if isinstance(value, dict):
        return any(contains_forbidden_path(item) for item in value.values())
    return False


def command_baseline_args(command: list[str]) -> list[str]:
    baselines = []
    for index, token in enumerate(command[:-1]):
        if token == "--baseline":
            baselines.append(command[index + 1])
    return baselines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--expected-baseline", default=EXPECTED_BASELINE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.report.read_text(encoding="utf-8"))
    failures: list[str] = []
    jobs = data.get("jobs", [])
    if data.get("execute") is not False:
        failures.append("dry-run report has execute != false")
    if data.get("baseline") != args.expected_baseline:
        failures.append(f"report baseline mismatch: {data.get('baseline')}")
    if contains_forbidden_path(data):
        failures.append("report contains a hidden/test-looking path")

    total_requests = 0
    total_remaining = 0
    job_summaries = []
    for job in jobs:
        name = job.get("name", "")
        request_count = int(job.get("request_count", 0))
        remaining = int(job.get("remaining_responses", 0))
        total_requests += request_count
        total_remaining += remaining
        commands = job.get("commands", [])
        statuses = [command.get("status") for command in commands]
        if any(status != "dry_run" for status in statuses):
            failures.append(f"{name}: non-dry-run command status {statuses}")
        evaluator_baselines = []
        for command in commands:
            command_tokens = command.get("command", [])
            if isinstance(command_tokens, list):
                evaluator_baselines.extend(command_baseline_args(command_tokens))
        for baseline in evaluator_baselines:
            if baseline != args.expected_baseline:
                failures.append(f"{name}: evaluator baseline mismatch {baseline}")
        if request_count <= 0:
            failures.append(f"{name}: nonpositive request_count {request_count}")
        if remaining < 0 or remaining > request_count:
            failures.append(f"{name}: invalid remaining_responses {remaining}/{request_count}")
        job_summaries.append(
            {
                "name": name,
                "request_count": request_count,
                "remaining_responses": remaining,
                "pack": job.get("pack"),
                "pack_sha256": job.get("pack_sha256"),
                "responses": job.get("responses"),
                "command_statuses": statuses,
                "evaluator_baselines": evaluator_baselines,
            }
        )

    audit = {
        "goal": "audit SCADS queue dry-run guardrails",
        "report": str(args.report),
        "report_sha256": sha256(args.report),
        "expected_baseline": args.expected_baseline,
        "job_count": len(jobs),
        "total_request_count": total_requests,
        "total_remaining_responses": total_remaining,
        "passed": not failures,
        "failures": failures,
        "jobs": job_summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output), "passed": audit["passed"], "failures": failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
