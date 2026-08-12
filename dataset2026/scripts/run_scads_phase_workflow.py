#!/usr/bin/env python3
"""Run a SCADS validation phase plus its mandatory summary and gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
QUEUE_DIR = ROOT / "runs/api_smoke/scads_20260627_current_highwater_queue"
DEFAULT_BASELINE = (
    "runs/api_smoke/mlx_qwen3_0p6b_20260626_ratio_drop_numeric_frequency_prune/"
    "hasArea_frequency_drop_17_keep_sole.jsonl"
)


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


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], *, execute: bool) -> dict[str, Any]:
    completed = subprocess.run(command, cwd=ROOT, check=True)
    return {
        "command": command,
        "status": "completed",
        "returncode": completed.returncode,
        "execute": execute,
    }


def path_for(phase: str, suffix: str) -> Path:
    return QUEUE_DIR / f"validation_queue_{phase}_{suffix}.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="capacity_first")
    parser.add_argument("--execute", action="store_true", help="Actually call the configured endpoint.")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run the execute-mode preflight audits and exit before endpoint calls.",
    )
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", default=DEFAULT_BASELINE)
    args = parser.parse_args()

    baseline = args.baseline

    if args.preflight_only and args.execute:
        raise SystemExit("Use either --execute or --preflight-only, not both.")

    mode = "run" if args.execute else "dry_run"
    run_report = path_for(args.phase, f"{mode}_report")
    audit_report = path_for(args.phase, f"{mode}_audit")
    model_budget_report = path_for(args.phase, f"{mode}_model_budget_audit")
    preflight_report = path_for(args.phase, "preflight_dry_run_report")
    preflight_audit_report = path_for(args.phase, "preflight_dry_run_audit")
    preflight_model_budget_report = path_for(args.phase, "preflight_model_budget_audit")
    summary_report = path_for(args.phase, f"{mode}_summary")
    gate_report = path_for(args.phase, f"{mode}_gate")
    workflow_report = args.output or path_for(args.phase, f"{mode}_workflow")

    env_state = effective_env_state()
    if args.execute and (not env_state["effective_api_base_present"] or not env_state["effective_api_key_present"]):
        raise SystemExit("Set LMKBC_API_BASE/LMKBC_API_KEY, or set SCADS_API_KEY/SCADSAI_API_KEY before using --execute.")

    commands: list[dict[str, Any]] = []
    if args.execute or args.preflight_only:
        preflight_command = [
            sys.executable,
            "scripts/run_scads_validation_queue.py",
            "--phase",
            args.phase,
            "--report",
            str(preflight_report.relative_to(ROOT)),
            "--timeout",
            str(args.timeout),
            "--retries",
            str(args.retries),
            "--baseline",
            baseline,
        ]
        commands.append(run(preflight_command, execute=False))
        commands.append(
            run(
                [
                    sys.executable,
                    "scripts/audit_scads_queue_dry_run.py",
                    str(preflight_report.relative_to(ROOT)),
                    "--expected-baseline",
                    baseline,
                    "--output",
                    str(preflight_audit_report.relative_to(ROOT)),
                ],
                execute=False,
            )
        )
        commands.append(
            run(
                [
                    sys.executable,
                    "scripts/audit_scads_queue_model_budget.py",
                    str(preflight_report.relative_to(ROOT)),
                    "--output",
                    str(preflight_model_budget_report.relative_to(ROOT)),
                ],
                execute=False,
            )
        )

    if args.preflight_only:
        preflight_data = json.loads(preflight_report.read_text(encoding="utf-8"))
        report = {
            "goal": "run SCADS phase with mandatory summary and promotion gate",
            "phase": args.phase,
            "execute": False,
            "preflight_only": True,
            "env_state": env_state,
            "baseline": preflight_data.get("baseline"),
            "preflight_report": str(preflight_report.relative_to(ROOT)),
            "preflight_audit_report": str(preflight_audit_report.relative_to(ROOT)),
            "preflight_model_budget_report": str(preflight_model_budget_report.relative_to(ROOT)),
            "run_report": "",
            "audit_report": "",
            "model_budget_report": "",
            "summary_report": "",
            "gate_report": "",
            "completed_responses": None,
            "remaining_responses": sum(int(job.get("remaining_responses") or 0) for job in preflight_data.get("jobs", [])),
            "candidate_count": None,
            "promotable_count": None,
            "commands": commands,
            "sha256": {
                "preflight_report": sha256(preflight_report),
                "preflight_audit_report": sha256(preflight_audit_report),
                "preflight_model_budget_report": sha256(preflight_model_budget_report),
            },
        }
        workflow_report.parent.mkdir(parents=True, exist_ok=True)
        workflow_report.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "workflow_report": str(workflow_report),
                    "sha256": sha256(workflow_report),
                    "phase": args.phase,
                    "preflight_only": True,
                    "remaining_responses": report["remaining_responses"],
                },
                indent=2,
            )
        )
        return

    queue_command = [
        sys.executable,
        "scripts/run_scads_validation_queue.py",
        "--phase",
        args.phase,
        "--report",
        str(run_report.relative_to(ROOT)),
        "--timeout",
        str(args.timeout),
        "--retries",
        str(args.retries),
        "--baseline",
        baseline,
    ]
    if args.execute:
        queue_command.insert(2, "--execute")
    commands.append(run(queue_command, execute=args.execute))

    if not args.execute:
        commands.append(
            run(
                [
                    sys.executable,
                    "scripts/audit_scads_queue_dry_run.py",
                    str(run_report.relative_to(ROOT)),
                    "--expected-baseline",
                    baseline,
                    "--output",
                    str(audit_report.relative_to(ROOT)),
                ],
                execute=False,
            )
        )
        commands.append(
            run(
                [
                    sys.executable,
                    "scripts/audit_scads_queue_model_budget.py",
                    str(run_report.relative_to(ROOT)),
                    "--output",
                    str(model_budget_report.relative_to(ROOT)),
                ],
                execute=False,
            )
        )

    commands.append(
        run(
            [
                sys.executable,
                "scripts/summarize_scads_phase_result.py",
                str(run_report.relative_to(ROOT)),
                "--output",
                str(summary_report.relative_to(ROOT)),
            ],
            execute=args.execute,
        )
    )
    commands.append(
        run(
            [
                sys.executable,
                "scripts/gate_scads_phase_candidates.py",
                str(summary_report.relative_to(ROOT)),
                "--baseline",
                baseline,
                "--output",
                str(gate_report.relative_to(ROOT)),
                "--bootstraps",
                str(args.bootstraps),
            ],
            execute=args.execute,
        )
    )

    run_data = json.loads(run_report.read_text(encoding="utf-8"))
    summary_data = json.loads(summary_report.read_text(encoding="utf-8"))
    gate_data = json.loads(gate_report.read_text(encoding="utf-8"))
    report = {
        "goal": "run SCADS phase with mandatory summary and promotion gate",
        "phase": args.phase,
        "execute": args.execute,
        "preflight_only": False,
        "env_state": env_state,
        "baseline": run_data.get("baseline"),
        "preflight_report": str(preflight_report.relative_to(ROOT)) if preflight_report.exists() else "",
        "preflight_audit_report": str(preflight_audit_report.relative_to(ROOT)) if preflight_audit_report.exists() else "",
        "preflight_model_budget_report": (
            str(preflight_model_budget_report.relative_to(ROOT)) if preflight_model_budget_report.exists() else ""
        ),
        "run_report": str(run_report.relative_to(ROOT)),
        "audit_report": str(audit_report.relative_to(ROOT)) if audit_report.exists() else "",
        "model_budget_report": str(model_budget_report.relative_to(ROOT)) if model_budget_report.exists() else "",
        "summary_report": str(summary_report.relative_to(ROOT)),
        "gate_report": str(gate_report.relative_to(ROOT)),
        "completed_responses": summary_data.get("completed_responses"),
        "remaining_responses": summary_data.get("remaining_responses"),
        "candidate_count": gate_data.get("candidate_count"),
        "promotable_count": gate_data.get("promotable_count"),
        "commands": commands,
        "sha256": {
            **({"preflight_report": sha256(preflight_report)} if preflight_report.exists() else {}),
            **({"preflight_audit_report": sha256(preflight_audit_report)} if preflight_audit_report.exists() else {}),
            **(
                {"preflight_model_budget_report": sha256(preflight_model_budget_report)}
                if preflight_model_budget_report.exists()
                else {}
            ),
            "run_report": sha256(run_report),
            **({"audit_report": sha256(audit_report)} if audit_report.exists() else {}),
            **({"model_budget_report": sha256(model_budget_report)} if model_budget_report.exists() else {}),
            "summary_report": sha256(summary_report),
            "gate_report": sha256(gate_report),
        },
    }
    workflow_report.parent.mkdir(parents=True, exist_ok=True)
    workflow_report.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "workflow_report": str(workflow_report),
                "sha256": sha256(workflow_report),
                "phase": args.phase,
                "execute": args.execute,
                "remaining_responses": report["remaining_responses"],
                "candidate_count": report["candidate_count"],
                "promotable_count": report["promotable_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
