#!/usr/bin/env python3
"""Audit that the current SCADS capacity-first execution state is ready."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPECTED_BASELINE = (
    "runs/api_smoke/mlx_qwen3_0p6b_20260626_ratio_drop_numeric_frequency_prune/"
    "hasArea_frequency_drop_17_keep_sole.jsonl"
)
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
DEFAULT_RECOMMENDATION = (
    ROOT
    / "runs/api_smoke/scads_20260627_current_highwater_queue/"
    / "validation_queue_next_action_current_highwater_recommendation.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "runs/api_smoke/scads_20260627_current_highwater_queue/"
    / "validation_queue_capacity_first_fallback_guard_execution_readiness_audit.json"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def effective_env_state() -> dict[str, Any]:
    scads_key_present = bool(os.environ.get("SCADS_API_KEY") or os.environ.get("SCADSAI_API_KEY"))
    scads_base_present = bool(os.environ.get("SCADS_API_BASE"))
    effective_base_present = bool(os.environ.get("LMKBC_API_BASE") or scads_base_present or scads_key_present)
    effective_key_present = bool(os.environ.get("LMKBC_API_KEY") or scads_key_present)
    return {
        "LMKBC_API_BASE_present": bool(os.environ.get("LMKBC_API_BASE")),
        "LMKBC_API_KEY_present": bool(os.environ.get("LMKBC_API_KEY")),
        "SCADS_API_BASE_present": scads_base_present,
        "SCADS_API_KEY_present": bool(os.environ.get("SCADS_API_KEY")),
        "SCADSAI_API_KEY_present": bool(os.environ.get("SCADSAI_API_KEY")),
        "effective_api_base_present": effective_base_present,
        "effective_api_key_present": effective_key_present,
        "LMKBC_MODEL": os.environ.get("LMKBC_MODEL", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    parser.add_argument("--recommendation", type=Path, default=DEFAULT_RECOMMENDATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--expected-baseline", default=DEFAULT_EXPECTED_BASELINE)
    args = parser.parse_args()

    plan = load(args.plan)
    workflow = load(args.workflow)
    recommendation = load(args.recommendation)
    failures: list[str] = []

    expected_baseline = args.expected_baseline
    baseline_path = ROOT / expected_baseline
    if not baseline_path.exists():
        failures.append(f"baseline missing: {expected_baseline}")
    baseline_sha = sha256(baseline_path) if baseline_path.exists() else ""
    if plan.get("baseline") != expected_baseline:
        failures.append(f"plan baseline mismatch: {plan.get('baseline')}")
    if workflow.get("baseline") != expected_baseline:
        failures.append(f"workflow baseline mismatch: {workflow.get('baseline')}")
    if baseline_path.exists() and plan.get("baseline_sha256") and plan.get("baseline_sha256") != baseline_sha:
        failures.append("baseline SHA mismatch")
    if recommendation.get("baseline_macro_f1") != plan.get("baseline_macro_f1"):
        failures.append("recommendation baseline macro does not match plan")
    if recommendation.get("action") != "execute_current_phase":
        failures.append(f"recommendation action is not execute_current_phase: {recommendation.get('action')}")
    if recommendation.get("recommended_phase") != "capacity_first":
        failures.append(f"recommendation phase is not capacity_first: {recommendation.get('recommended_phase')}")
    if workflow.get("phase") != "capacity_first":
        failures.append(f"workflow phase is not capacity_first: {workflow.get('phase')}")
    if workflow.get("execute") is not False:
        failures.append("workflow readiness input should be a dry-run")
    if int(workflow.get("remaining_responses") or 0) != 400:
        failures.append(f"capacity_first remaining responses expected 400, got {workflow.get('remaining_responses')}")
    if int(workflow.get("candidate_count") or 0) != 0:
        failures.append("dry-run workflow should not have candidates")
    if int(workflow.get("promotable_count") or 0) != 0:
        failures.append("dry-run workflow should not have promotable candidates")

    model_budget_report_text = workflow.get("model_budget_report") or workflow.get("preflight_model_budget_report") or ""
    model_budget_report = resolve(model_budget_report_text) if model_budget_report_text else None
    model_budget = load(model_budget_report) if model_budget_report else {}
    if not model_budget.get("passed"):
        failures.append("model-budget audit did not pass")
    if float(model_budget.get("unique_model_parameter_sum_b") or 0) > 32.0:
        failures.append("model-budget audit exceeds 32B")
    checked = model_budget.get("known_constraint_checked") or {}
    if checked.get("provider_fallbacks_disabled") is not True:
        failures.append("model-budget audit did not confirm provider fallbacks are disabled")

    env_state = effective_env_state()
    ready_to_execute_now = (
        not failures
        and env_state["effective_api_base_present"]
        and env_state["effective_api_key_present"]
    )
    report = {
        "goal": "audit readiness for capacity_first hosted execution",
        "passed": not failures,
        "ready_to_execute_now": ready_to_execute_now,
        "failures": failures,
        "env_state": env_state,
        "baseline": expected_baseline,
        "baseline_sha256": baseline_sha,
        "plan": str(args.plan),
        "plan_sha256": sha256(args.plan),
        "workflow": str(args.workflow),
        "workflow_sha256": sha256(args.workflow),
        "recommendation": str(args.recommendation),
        "recommendation_sha256": sha256(args.recommendation),
        "model_budget_report": str(model_budget_report) if model_budget_report else "",
        "model_budget_report_sha256": sha256(model_budget_report) if model_budget_report else "",
        "provider_fallbacks_disabled": checked.get("provider_fallbacks_disabled") is True,
        "recommended_command": recommendation.get("recommended_command"),
        "note": "passed=true means artifacts are ready; ready_to_execute_now also requires an effective API base and key. SCADS_API_KEY/SCADSAI_API_KEY imply the default SCADS base URL.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "passed": report["passed"],
                "ready_to_execute_now": ready_to_execute_now,
                "failures": failures,
            },
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
