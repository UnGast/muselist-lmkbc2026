#!/usr/bin/env python3
"""Audit the staged SCADS execution plan against queue dry-run guardrails."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED_BASELINE = (
    "runs/api_smoke/mlx_qwen3_0p6b_20260626_ratio_drop_numeric_frequency_prune/"
    "hasArea_frequency_drop_17_keep_sole.jsonl"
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-baseline", default=EXPECTED_BASELINE)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    failures: list[str] = []

    if plan.get("baseline") != args.expected_baseline:
        failures.append(f"baseline mismatch: {plan.get('baseline')}")
    if contains_forbidden_path(plan):
        failures.append("plan contains hidden/test-looking path")

    dry_run_path = Path(plan["dry_run_report"])
    priority_path = Path(plan["priority_report"])
    dry_run = json.loads(dry_run_path.read_text(encoding="utf-8"))
    priority = json.loads(priority_path.read_text(encoding="utf-8"))
    if sha256(dry_run_path) != plan.get("dry_run_report_sha256"):
        failures.append("dry-run report SHA mismatch")
    if sha256(priority_path) != plan.get("priority_report_sha256"):
        failures.append("priority report SHA mismatch")
    if dry_run.get("baseline") != args.expected_baseline:
        failures.append(f"dry-run baseline mismatch: {dry_run.get('baseline')}")
    if priority.get("baseline_macro_f1") != plan.get("baseline_macro_f1"):
        failures.append("priority/plan baseline macro mismatch")
    if priority.get("total_remaining_requests") != plan.get("total_remaining_requests"):
        failures.append("priority/plan total remaining mismatch")

    dry_jobs = {job["name"]: job for job in dry_run.get("jobs", [])}
    phase_names = set(plan.get("queue_phase_names", []))
    planned_jobs: set[str] = set()
    ordered_phase_summaries: list[dict[str, Any]] = []
    previous_rank = 0
    previous_cumulative = 0
    for phase in plan.get("ordered_phases", []):
        name = phase.get("phase")
        rank = int(phase.get("rank", 0))
        remaining = int(phase.get("remaining_requests", -1))
        cumulative = int(phase.get("cumulative_requests", -1))
        tokens = phase.get("command_tokens")
        if rank != previous_rank + 1:
            failures.append(f"{name}: non-contiguous rank {rank}")
        if cumulative != previous_cumulative + remaining:
            failures.append(f"{name}: cumulative mismatch")
        if name not in phase_names:
            failures.append(f"{name}: phase not in queue_phase_names")
        if not isinstance(tokens, list) or "--execute" not in tokens or "--phase" not in tokens:
            failures.append(f"{name}: missing structured execute command tokens")
        elif tokens[tokens.index("--phase") + 1] != name:
            failures.append(f"{name}: command phase mismatch")
        phase_jobs = phase.get("jobs", [])
        for job_name in phase_jobs:
            if job_name not in dry_jobs:
                failures.append(f"{name}: unknown job {job_name}")
            planned_jobs.add(job_name)
        dry_remaining = sum(int(dry_jobs[job_name]["remaining_responses"]) for job_name in phase_jobs if job_name in dry_jobs)
        if dry_remaining != remaining:
            failures.append(f"{name}: remaining_requests {remaining} != dry-run job sum {dry_remaining}")
        ordered_phase_summaries.append(
            {
                "phase": name,
                "rank": rank,
                "remaining_requests": remaining,
                "cumulative_requests": cumulative,
                "jobs": phase_jobs,
            }
        )
        previous_rank = rank
        previous_cumulative = cumulative

    unique_planned_remaining = sum(
        int(dry_jobs[name]["remaining_responses"]) for name in planned_jobs if name in dry_jobs
    )
    unplanned = [
        {
            "name": name,
            "remaining_responses": int(job["remaining_responses"]),
            "reason": job.get("reason", ""),
        }
        for name, job in sorted(dry_jobs.items())
        if name not in planned_jobs and int(job.get("remaining_responses", 0)) > 0
    ]
    unplanned_remaining = sum(item["remaining_responses"] for item in unplanned)
    if unique_planned_remaining != plan.get("unique_planned_remaining_requests"):
        failures.append("unique planned remaining mismatch")
    if unplanned_remaining != plan.get("unplanned_remaining_requests"):
        failures.append("unplanned remaining mismatch")
    if unique_planned_remaining + unplanned_remaining != plan.get("total_remaining_requests"):
        failures.append("planned + unplanned does not equal total remaining")

    audit = {
        "goal": "audit SCADS hosted execution plan",
        "plan": str(args.plan),
        "plan_sha256": sha256(args.plan),
        "expected_baseline": args.expected_baseline,
        "phase_count": len(plan.get("ordered_phases", [])),
        "job_count": len(dry_jobs),
        "unique_planned_remaining_requests": unique_planned_remaining,
        "unplanned_remaining_requests": unplanned_remaining,
        "unplanned_jobs": unplanned,
        "ordered_phases": ordered_phase_summaries,
        "passed": not failures,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output), "passed": audit["passed"], "failures": failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
