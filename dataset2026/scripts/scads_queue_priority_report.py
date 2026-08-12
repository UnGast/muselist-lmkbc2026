#!/usr/bin/env python3
"""Build a priority report for the validation-only SCADS queue."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ERROR_INVENTORY = (
    ROOT
    / "runs"
    / "api_smoke"
    / "mlx_qwen3_0p6b_20260626_area_thinking_error_inventory"
    / "current_error_inventory_report.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260627_current_highwater_queue"
    / "validation_queue_priority_report.json"
)


JOB_RELATIONS = {
    "border_hard_direct": "countryLandBordersCountry",
    "border_hard_consensus": "countryLandBordersCountry",
    "award": "awardWonBy",
    "award_institutional": "awardWonBy",
    "capacity_context": "hasCapacity",
    "capacity_context_fewshot3": "hasCapacity",
    "capacity_official": "hasCapacity",
    "capacity_choice": "hasCapacity",
    "capacity_precision_recall": "hasCapacity",
    "capacity_hard_precision_recall": "hasCapacity",
    "capacity_hard_official": "hasCapacity",
    "area": "hasArea",
    "area_full": "hasArea",
    "area_single_s3_recheck": "hasArea",
    "area_precision_recall": "hasArea",
    "area_hard_precision_recall": "hasArea",
    "area_hard_single": "hasArea",
    "death": "personHasCityOfDeath",
    "death_precision_recall": "personHasCityOfDeath",
    "death_place_recall_fewshot2": "personHasCityOfDeath",
    "death_hard_precision_recall": "personHasCityOfDeath",
    "death_hard_strict": "personHasCityOfDeath",
    "death_hard_place_recall": "personHasCityOfDeath",
    "stock_direct": "companyTradesAtStockExchange",
    "stock_nullable": "companyTradesAtStockExchange",
    "stock_hard_direct": "companyTradesAtStockExchange",
    "stock_hard_nullable": "companyTradesAtStockExchange",
}

PHASE_REASONS = {
    "border_hard_scout": "border is already strong; one-row validation-only diagnostic for complete hard-row queue coverage",
    "award_precision": "award is weakest in absolute F1; institutional prompt targets a known award-list artifact/failure mode",
    "capacity_first": "largest current official headroom; capacity is the biggest gap to 0.70",
    "capacity_fewshot_recheck": "capacity has largest headroom; rechecks a previously complementary released-train few-shot capacity-context prompt on the current high-water",
    "capacity_precision_recall": "capacity has largest headroom; high-recall prompt asks for up to three remembered official/common capacity figures",
    "capacity_hard_scout": "capacity has largest headroom; validation-only diagnostic over current zero-F1 capacity rows before spending full-relation budget",
    "capacity_choice_recheck": "capacity has largest headroom; candidate-choice verifier targets multi-value capacity rows without adding new numbers",
    "cheap_weak_relation_scout": "low request count probes for weak award and current-empty area recall",
    "area_full_recheck": "second-largest current official headroom; full-area prompt covers non-empty hasArea errors",
    "area_single_s3_recheck": "second-largest current official headroom; rechecks the older full-validation area single-value three-sample prompt",
    "area_precision_recall": "second-largest current official headroom; high-recall area prompt asks for remembered square-kilometer figures",
    "area_hard_scout": "area has second-largest headroom; validation-only diagnostic over current zero-F1 area rows before spending more hosted budget",
    "death_recall": "large current-empty death-city recall pool",
    "death_precision_recall": "large death-city headroom; full-validation prompt tests additions and replacements with stricter abstention",
    "death_place_recall_recheck": "large death-city headroom; rechecks the previously useful full-validation place-recall prompt with two released-train few-shot examples",
    "death_hard_scout": "death-city has large headroom; validation-only diagnostic over current zero-F1 death-city rows",
    "stock_low_priority": "stock has modest remaining headroom and should follow capacity unless budget is ample",
    "stock_hard_scout": "stock has modest headroom; validation-only diagnostic over current zero-F1 stock rows at low request cost",
}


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--error-inventory", type=Path, default=DEFAULT_ERROR_INVENTORY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    inventory = json.loads(args.error_inventory.read_text(encoding="utf-8"))
    relation_report = inventory["relation_report"]
    queue = load_queue_module()

    jobs: list[dict[str, Any]] = []
    for name, job in queue.JOBS.items():
        status = queue.validate_job(job)
        relation = JOB_RELATIONS.get(name, "")
        relation_headroom = (
            relation_report.get(relation, {}).get("official_macro_gain_if_relation_perfect", 0.0)
            if relation
            else 0.0
        )
        jobs.append(
            {
                "name": name,
                "relation": relation,
                "request_count": status["request_count"],
                "completed_responses": status["completed_responses"],
                "remaining_responses": status["remaining_responses"],
                "pack": status["pack"],
                "pack_sha256": status["pack_sha256"],
                "relation_perfect_headroom": relation_headroom,
                "headroom_per_100_remaining_requests": (
                    relation_headroom * 100 / status["remaining_responses"]
                    if status["remaining_responses"]
                    else 0.0
                ),
                "reason": status["reason"],
            }
        )

    phases = []
    for phase_name, phase_job_names in queue.PHASES.items():
        if phase_name == "all":
            continue
        phase_jobs = [job for job in jobs if job["name"] in set(phase_job_names)]
        phases.append(
            {
                "name": phase_name,
                "jobs": [job["name"] for job in phase_jobs],
                "remaining_requests": sum(job["remaining_responses"] for job in phase_jobs),
                "relations": sorted({job["relation"] for job in phase_jobs}),
                "max_relation_headroom": max((job["relation_perfect_headroom"] for job in phase_jobs), default=0.0),
                "reason": PHASE_REASONS[phase_name],
            }
        )

    report = {
        "goal": "prioritize validation-only SCADS jobs for LM-KBC 0.70 push",
        "baseline_macro_f1": inventory["baseline_macro_f1"],
        "gap_to_0p70": inventory["gap_to_0p70"],
        "error_inventory": str(args.error_inventory),
        "error_inventory_sha256": sha256(args.error_inventory),
        "policy": "Run validation only. Do not run hidden/test packs until validation fixes a policy and the decision is documented.",
        "jobs_by_absolute_relation_headroom": sorted(
            jobs,
            key=lambda row: (row["relation_perfect_headroom"], -row["remaining_responses"]),
            reverse=True,
        ),
        "jobs_by_headroom_per_100_remaining_requests": sorted(
            jobs,
            key=lambda row: row["headroom_per_100_remaining_requests"],
            reverse=True,
        ),
        "recommended_phases": phases,
        "total_remaining_requests": sum(job["remaining_responses"] for job in jobs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "total_remaining_requests": report["total_remaining_requests"],
                "recommended_phases": phases,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
