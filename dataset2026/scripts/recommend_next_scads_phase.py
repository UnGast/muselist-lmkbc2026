#!/usr/bin/env python3
"""Recommend the next SCADS queue action from the plan and latest workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = (
    ROOT
    / "runs/api_smoke/scads_20260627_current_highwater_queue/"
    / "validation_queue_execution_plan_current_highwater.json"
)
DEFAULT_WORKFLOW = (
    ROOT
    / "runs/api_smoke/scads_20260627_current_highwater_queue/"
    / "validation_queue_capacity_first_fallback_guard_preflight_workflow.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "runs/api_smoke/scads_20260627_current_highwater_queue/"
    / "validation_queue_next_action_current_highwater_recommendation.json"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command_for_phase(phase: str, execute: bool, baseline: str) -> str:
    command = f".venv/bin/python scripts/run_scads_phase_workflow.py --phase {phase} --bootstraps 1000"
    if execute:
        command += " --execute"
    if baseline:
        command += f" --baseline {baseline}"
    return command


def next_ordered_phase(plan: dict[str, Any], phase: str) -> dict[str, Any] | None:
    phases = plan.get("ordered_phases", [])
    for index, item in enumerate(phases):
        if item.get("phase") == phase:
            if index + 1 < len(phases):
                return phases[index + 1]
            return None
    return phases[0] if phases else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    workflow = json.loads(args.workflow.read_text(encoding="utf-8"))
    baseline = str(plan.get("baseline") or workflow.get("baseline") or "")
    phase = workflow.get("phase") or ""
    execute = bool(workflow.get("execute"))
    remaining = int(workflow.get("remaining_responses") or 0)
    promotable = int(workflow.get("promotable_count") or 0)
    candidates = int(workflow.get("candidate_count") or 0)

    if not execute:
        action = "execute_current_phase"
        reason = "latest workflow is only a dry-run; no endpoint responses have been collected"
        recommended_phase = phase or (plan.get("ordered_phases") or [{}])[0].get("phase", "")
        command = command_for_phase(recommended_phase, execute=True, baseline=baseline)
    elif remaining > 0:
        action = "resume_current_phase"
        reason = "executed workflow still has remaining responses"
        recommended_phase = phase
        command = command_for_phase(recommended_phase, execute=True, baseline=baseline)
    elif promotable > 0:
        action = "inspect_promotable_candidates"
        reason = "gate found promotable validation candidates; inspect changed-row TSVs before packaging"
        recommended_phase = phase
        command = ""
    else:
        next_phase = next_ordered_phase(plan, phase)
        recommended_phase = next_phase.get("phase") if next_phase else ""
        if recommended_phase:
            action = "advance_to_next_phase"
            reason = f"phase {phase} has no promotable candidates; continue the pre-registered plan"
            command = command_for_phase(recommended_phase, execute=True, baseline=baseline)
        else:
            action = "no_planned_phase_remaining"
            reason = "workflow phase is last in the ordered plan"
            command = ""

    report = {
        "goal": "recommend next SCADS phase action",
        "plan": str(args.plan),
        "plan_sha256": sha256(args.plan),
        "workflow": str(args.workflow),
        "workflow_sha256": sha256(args.workflow),
        "baseline_macro_f1": plan.get("baseline_macro_f1"),
        "gap_to_0p70": plan.get("gap_to_0p70"),
        "latest_phase": phase,
        "latest_execute": execute,
        "latest_remaining_responses": remaining,
        "latest_candidate_count": candidates,
        "latest_promotable_count": promotable,
        "action": action,
        "reason": reason,
        "recommended_phase": recommended_phase,
        "recommended_command": command,
        "guardrails": [
            "Use only validation queue phases.",
            "Inspect gate output and changed-row TSVs before promotion or hidden/test packaging.",
            "Keep safe default separate from validation/leaderboard probes.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "action": action,
                "recommended_phase": recommended_phase,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
