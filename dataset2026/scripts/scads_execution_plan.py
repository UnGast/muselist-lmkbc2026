#!/usr/bin/env python3
"""Generate a staged execution plan for the guarded SCADS validation queue."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRIORITY_REPORT = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260627_current_highwater_queue"
    / "validation_queue_priority_current_highwater_report.json"
)
DEFAULT_DRY_RUN_REPORT = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260627_current_highwater_queue"
    / "validation_queue_all_current_highwater_dry_run_report.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260627_current_highwater_queue"
    / "validation_queue_execution_plan_current_highwater.json"
)

PHASE_ORDER = [
    "capacity_first",
    "capacity_fewshot_recheck",
    "capacity_precision_recall",
    "capacity_choice_recheck",
    "area_precision_recall",
    "area_single_s3_recheck",
    "death_recall",
    "death_place_recall_recheck",
    "death_precision_recall",
    "award_precision",
    "area_full_recheck",
    "cheap_weak_relation_scout",
    "capacity_hard_scout",
    "area_hard_scout",
    "death_hard_scout",
    "stock_hard_scout",
    "stock_low_priority",
    "border_hard_scout",
]

PHASE_NOTES = {
    "capacity_first": "First spend. Capacity is the largest measured headroom relation.",
    "capacity_fewshot_recheck": "Run after capacity_first because it reuses a previously complementary full-validation capacity prompt.",
    "capacity_precision_recall": "Run if capacity remains a large gap after the first capacity phases.",
    "capacity_choice_recheck": "Run after new capacity recall sources exist; it targets current multi-value disambiguation.",
    "area_precision_recall": "Preferred first area spend because it asks for up to three remembered area values.",
    "area_single_s3_recheck": "Compare against area_precision_recall; prior single-area merges were weak.",
    "death_recall": "Current-empty death-city fallback pool; run after capacity/area because death alone nearly but does not quite reach 0.70.",
    "death_place_recall_recheck": "Preferred death recheck from older full-validation place-recall signal; require robustness before promotion.",
    "death_precision_recall": "Alternative full-validation death prompt for additions/replacements.",
    "award_precision": "Cheap award run; award headroom is small in macro terms but absolute F1 is weak.",
    "area_full_recheck": "Lower-cost single-sample area baseline recheck.",
    "cheap_weak_relation_scout": "Small smoke phase only; useful when endpoint access is uncertain.",
    "capacity_hard_scout": "Validation-label hard-row diagnostic only; do not transfer row selection to hidden/test.",
    "area_hard_scout": "Validation-label hard-row diagnostic only; do not transfer row selection to hidden/test.",
    "death_hard_scout": "Validation-label hard-row diagnostic only; do not transfer row selection to hidden/test.",
    "stock_hard_scout": "Low-cost validation-label hard-row diagnostic for stock.",
    "stock_low_priority": "Stock has modest headroom; run only after larger gaps are addressed.",
    "border_hard_scout": "Negligible-cost completeness diagnostic; not a path to 0.70.",
}

def evaluation_gates(baseline_macro_f1: float) -> list[str]:
    return [
    "Run only validation packs through scripts/run_scads_validation_queue.py; do not run hidden/test packs from this queue.",
    "After each executed phase, run its evaluator and inspect relation-level F1, precision, recall, changed rows, and false-positive/false-negative tradeoff.",
    f"Before promoting a candidate, run bootstrap or cross-fit robustness where applicable and compare against the current {baseline_macro_f1:.10f} validation high-water baseline.",
    "Treat validation-label hard-row phases as prompt-quality diagnostics only; never use their row-selection rule for hidden/test predictions.",
    "Do not package or submit hidden/test outputs until the validation policy, artifact path, score, hashes, and promotion rationale are documented.",
    "Preserve the safe default package separately from validation/leaderboard probes.",
    ]


def load_queue_module():
    script = ROOT / "scripts" / "run_scads_validation_queue.py"
    spec = importlib.util.spec_from_file_location("run_scads_validation_queue", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def index_phases(priority: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {phase["name"]: phase for phase in priority["recommended_phases"]}


def command_tokens_for_phase(phase: str, baseline: str) -> list[str]:
    report = (
        "runs/api_smoke/scads_20260627_current_highwater_queue/"
        f"validation_queue_{phase}_run_report.json"
    )
    return [
        ".venv/bin/python",
        "scripts/run_scads_validation_queue.py",
        "--execute",
        "--phase",
        phase,
        "--report",
        report,
        "--baseline",
        baseline,
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--priority-report", type=Path, default=DEFAULT_PRIORITY_REPORT)
    parser.add_argument("--dry-run-report", type=Path, default=DEFAULT_DRY_RUN_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    priority = json.loads(args.priority_report.read_text(encoding="utf-8"))
    dry_run = json.loads(args.dry_run_report.read_text(encoding="utf-8"))
    queue = load_queue_module()
    phase_by_name = index_phases(priority)

    missing = [phase for phase in PHASE_ORDER if phase not in phase_by_name]
    if missing:
        raise SystemExit(f"Missing phases from priority report: {', '.join(missing)}")

    ordered = []
    cumulative = 0
    planned_jobs: set[str] = set()
    for rank, phase_name in enumerate(PHASE_ORDER, start=1):
        phase = phase_by_name[phase_name]
        remaining = phase["remaining_requests"]
        cumulative += remaining
        planned_jobs.update(phase["jobs"])
        command_tokens = command_tokens_for_phase(phase_name, dry_run["baseline"])
        ordered.append(
            {
                "rank": rank,
                "phase": phase_name,
                "jobs": phase["jobs"],
                "relations": phase["relations"],
                "remaining_requests": remaining,
                "cumulative_requests": cumulative,
                "max_relation_headroom": phase["max_relation_headroom"],
                "reason": phase["reason"],
                "execution_note": PHASE_NOTES[phase_name],
                "command": " ".join(command_tokens),
                "command_tokens": command_tokens,
            }
        )

    job_status = {job["name"]: job for job in dry_run["jobs"]}
    unplanned_jobs = [
        {
            "name": name,
            "remaining_responses": job["remaining_responses"],
            "reason": job["reason"],
        }
        for name, job in sorted(job_status.items())
        if name not in planned_jobs and int(job.get("remaining_responses", 0)) > 0
    ]
    unique_planned_remaining = sum(
        int(job_status[name]["remaining_responses"])
        for name in planned_jobs
        if name in job_status
    )
    report = {
        "goal": "pre-registered hosted validation execution plan for the LM-KBC 0.70 push",
        "baseline": dry_run["baseline"],
        "baseline_macro_f1": priority["baseline_macro_f1"],
        "gap_to_0p70": priority["gap_to_0p70"],
        "total_remaining_requests": priority["total_remaining_requests"],
        "unique_planned_remaining_requests": unique_planned_remaining,
        "unplanned_remaining_requests": sum(item["remaining_responses"] for item in unplanned_jobs),
        "unplanned_jobs": unplanned_jobs,
        "priority_report": str(args.priority_report),
        "priority_report_sha256": sha256(args.priority_report),
        "dry_run_report": str(args.dry_run_report),
        "dry_run_report_sha256": sha256(args.dry_run_report),
        "queue_script": "scripts/run_scads_validation_queue.py",
        "queue_script_sha256": sha256(ROOT / "scripts" / "run_scads_validation_queue.py"),
        "model_budget_policy": "All queued packs must remain google/gemma-4-31B-it only, audited as 31B under the known <=32B cap.",
        "validation_only_policy": "No hidden/test/submission-looking paths are allowed in the guarded validation queue.",
        "evaluation_gates": evaluation_gates(float(priority["baseline_macro_f1"])),
        "ordered_phases": ordered,
        "job_status": job_status,
        "queue_phase_names": sorted(queue.PHASES),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "ordered_phase_count": len(ordered),
                "total_remaining_requests": report["total_remaining_requests"],
                "first_phases": [phase["phase"] for phase in ordered[:5]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
