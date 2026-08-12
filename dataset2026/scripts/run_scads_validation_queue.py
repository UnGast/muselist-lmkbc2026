#!/usr/bin/env python3
"""Run the approved SCADS/Gemma validation queue, never hidden/test packs.

This is an orchestration wrapper around the existing prompt runner and
evaluators. It defaults to dry-run mode; pass --execute to make endpoint calls.
Secrets are read from the environment by run_openai_prompt_pack.py and are not
written to reports.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = (
    ROOT
    / "runs/api_smoke/mlx_qwen3_0p6b_20260626_ratio_drop_numeric_frequency_prune/"
    / "hasArea_frequency_drop_17_keep_sole.jsonl"
)
BASELINE = DEFAULT_BASELINE
GOLD = ROOT / "data/val.jsonl"
QUEUE_DIR = ROOT / "runs/api_smoke/scads_20260627_current_highwater_queue"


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


@dataclass(frozen=True)
class QueueJob:
    name: str
    pack: Path
    responses: Path
    evaluator: list[str]
    request_count: int
    reason: str


JOBS = {
    "border_hard_direct": QueueJob(
        name="border_hard_direct",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_border_hard_scout/border_zero_f1_direct_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_border_hard_scout/border_zero_f1_direct_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_border",
        ],
        request_count=3,
        reason="diagnostic validation-only scout over current zero-F1 border row with nonempty validation label",
    ),
    "border_hard_consensus": QueueJob(
        name="border_hard_consensus",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_border_hard_scout/border_zero_f1_consensus_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_border_hard_scout/border_zero_f1_consensus_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_border",
        ],
        request_count=3,
        reason="diagnostic validation-only scout over current zero-F1 border row with nonempty validation label",
    ),
    "award": QueueJob(
        name="award",
        pack=ROOT / "runs/api_smoke/scads_20260626_award_ultra_precision_gemma_packs/award_ultra_precision_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_award_ultra_precision_gemma_packs/award_ultra_precision_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_award_ultra_precision_policy.py",
            "--responses",
            "runs/api_smoke/scads_20260626_award_ultra_precision_gemma_packs/award_ultra_precision_val_s3.responses.jsonl",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_award_ultra_precision_gemma_policy",
            "--drop-model-artifacts",
            "--drop-subject-echoes",
            "--drop-repeated-fragment-artifacts",
        ],
        request_count=30,
        reason="weakest relation; validation-only same-model ultra-precision award recall",
    ),
    "award_institutional": QueueJob(
        name="award_institutional",
        pack=ROOT / "runs/api_smoke/scads_20260626_award_institutional_packs/award_institutional_val_s4.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_award_institutional_packs/award_institutional_val_s4.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_award_ultra_precision_policy.py",
            "--responses",
            "runs/api_smoke/scads_20260626_award_institutional_packs/award_institutional_val_s4.responses.jsonl",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_award_institutional_gemma_policy",
            "--min-counts",
            "1,2,3,4",
            "--caps",
            "0,25,40,60,80",
            "--drop-model-artifacts",
            "--drop-subject-echoes",
            "--drop-repeated-fragment-artifacts",
        ],
        request_count=40,
        reason="weakest relation; institutional award rows are a known hallucinated-list failure mode",
    ),
    "area": QueueJob(
        name="area",
        pack=ROOT / "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/area_empty_val_area_single_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/area_empty_val_area_single_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/evaluate_current_empty_recall.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--source-rows",
            "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/current_empty_weak_val.jsonl",
            "--responses",
            "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/area_empty_val_area_single_s3.responses.jsonl",
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/area_gemma_validation",
            "--name",
            "area_empty_val_gemma_fallback",
            "--min-count",
            "1",
        ],
        request_count=21,
        reason="current-empty area recall without touching non-empty rows",
    ),
    "area_full": QueueJob(
        name="area_full",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_validation_packs/area_single_val_s1.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_validation_packs/area_single_val_s1.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_current_rebase_v2",
        ],
        request_count=100,
        reason="second-largest current official headroom; full validation hasArea single-value prompt",
    ),
    "area_single_s3_recheck": QueueJob(
        name="area_single_s3_recheck",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_single_recheck_packs/area_single_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_single_recheck_packs/area_single_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_area_single_recheck",
        ],
        request_count=300,
        reason="second-largest current official headroom; rechecks the older full-validation hasArea single-value three-sample prompt",
    ),
    "area_precision_recall": QueueJob(
        name="area_precision_recall",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_precision_recall_packs/area_precision_recall_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_precision_recall_packs/area_precision_recall_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_latest_highwater",
        ],
        request_count=300,
        reason="second-largest current official headroom; high-recall area prompt returning remembered square-kilometer figures",
    ),
    "capacity_context": QueueJob(
        name="capacity_context",
        pack=ROOT / "runs/api_smoke/scads_20260626_capacity_validation_packs/capacity_context_val_s1.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_capacity_validation_packs/capacity_context_val_s1.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_current_rebase_v2",
        ],
        request_count=100,
        reason="largest current official headroom; full validation hasCapacity context prompt",
    ),
    "capacity_context_fewshot3": QueueJob(
        name="capacity_context_fewshot3",
        pack=ROOT / "runs/api_smoke/scads_20260626_capacity_fewshot_packs/capacity_context_fewshot3_val_s1.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_capacity_fewshot_packs/capacity_context_fewshot3_val_s1.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_capacity_fewshot",
        ],
        request_count=100,
        reason="largest current official headroom; full validation hasCapacity context prompt with three released-train few-shot examples",
    ),
    "capacity_official": QueueJob(
        name="capacity_official",
        pack=ROOT / "runs/api_smoke/scads_20260626_capacity_validation_packs/capacity_official_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_capacity_validation_packs/capacity_official_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_current_rebase_v2",
        ],
        request_count=300,
        reason="largest current official headroom; full validation hasCapacity official-capacity prompt",
    ),
    "capacity_choice": QueueJob(
        name="capacity_choice",
        pack=ROOT / "runs/api_smoke/scads_20260626_capacity_choice_packs/capacity_choice_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_capacity_choice_packs/capacity_choice_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_capacity_choice_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--source-rows",
            "runs/api_smoke/scads_20260626_capacity_choice_packs/capacity_choice_val_s3.pack.source_rows.jsonl",
            "--responses",
            "runs/api_smoke/scads_20260626_capacity_choice_packs/capacity_choice_val_s3.responses.jsonl",
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_capacity_choice_policy",
        ],
        request_count=258,
        reason="capacity disambiguation; choose among current multi-value capacity candidates without injecting new numbers",
    ),
    "capacity_precision_recall": QueueJob(
        name="capacity_precision_recall",
        pack=ROOT / "runs/api_smoke/scads_20260626_capacity_precision_recall_packs/capacity_precision_recall_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_capacity_precision_recall_packs/capacity_precision_recall_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_latest_highwater",
        ],
        request_count=300,
        reason="largest current official headroom; high-recall capacity prompt returning up to three remembered official/common capacities",
    ),
    "capacity_hard_precision_recall": QueueJob(
        name="capacity_hard_precision_recall",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_capacity_hard_scout/capacity_zero_f1_precision_recall_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_capacity_hard_scout/capacity_zero_f1_precision_recall_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_capacity",
        ],
        request_count=168,
        reason="diagnostic validation-only scout over current zero-F1 capacity rows with nonempty validation labels",
    ),
    "capacity_hard_official": QueueJob(
        name="capacity_hard_official",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_capacity_hard_scout/capacity_zero_f1_official_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_capacity_hard_scout/capacity_zero_f1_official_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_capacity",
        ],
        request_count=168,
        reason="diagnostic validation-only scout over current zero-F1 capacity rows with nonempty validation labels",
    ),
    "area_hard_precision_recall": QueueJob(
        name="area_hard_precision_recall",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_area_hard_scout/area_zero_f1_precision_recall_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_area_hard_scout/area_zero_f1_precision_recall_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_area",
        ],
        request_count=138,
        reason="diagnostic validation-only scout over current zero-F1 area rows with nonempty validation labels",
    ),
    "area_hard_single": QueueJob(
        name="area_hard_single",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_area_hard_scout/area_zero_f1_single_val_s1.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_area_hard_scout/area_zero_f1_single_val_s1.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_area",
        ],
        request_count=46,
        reason="diagnostic validation-only scout over current zero-F1 area rows with nonempty validation labels",
    ),
    "death": QueueJob(
        name="death",
        pack=ROOT / "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/death_empty_val_place_recall_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/death_empty_val_place_recall_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/evaluate_current_empty_recall.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--source-rows",
            "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/current_empty_weak_val.jsonl",
            "--responses",
            "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/death_empty_val_place_recall_s3.responses.jsonl",
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_current_empty_weak_recall_packs/death_gemma_validation",
            "--name",
            "death_empty_val_gemma_fallback",
            "--min-count",
            "1",
        ],
        request_count=234,
        reason="largest current-empty death-city recall pool",
    ),
    "death_precision_recall": QueueJob(
        name="death_precision_recall",
        pack=ROOT / "runs/api_smoke/scads_20260626_death_precision_recall_packs/deathcity_precision_recall_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_death_precision_recall_packs/deathcity_precision_recall_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_latest_highwater",
        ],
        request_count=300,
        reason="large death-city headroom; full-validation precision/recall prompt can test additions and replacements",
    ),
    "death_place_recall_fewshot2": QueueJob(
        name="death_place_recall_fewshot2",
        pack=ROOT / "runs/api_smoke/scads_20260626_death_place_recall_recheck_packs/deathcity_place_recall_fewshot2_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_death_place_recall_recheck_packs/deathcity_place_recall_fewshot2_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_death_place_recall_recheck",
        ],
        request_count=300,
        reason="large death-city headroom; rechecks the previously useful full-validation place-recall prompt with two released-train few-shot examples",
    ),
    "death_hard_precision_recall": QueueJob(
        name="death_hard_precision_recall",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_death_hard_scout/death_zero_f1_precision_recall_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_death_hard_scout/death_zero_f1_precision_recall_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_death",
        ],
        request_count=135,
        reason="diagnostic validation-only scout over current zero-F1 death-city rows with nonempty validation labels",
    ),
    "death_hard_strict": QueueJob(
        name="death_hard_strict",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_death_hard_scout/death_zero_f1_strict_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_death_hard_scout/death_zero_f1_strict_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_death",
        ],
        request_count=135,
        reason="diagnostic validation-only scout over current zero-F1 death-city rows with nonempty validation labels",
    ),
    "death_hard_place_recall": QueueJob(
        name="death_hard_place_recall",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_death_hard_scout/death_zero_f1_place_recall_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_death_hard_scout/death_zero_f1_place_recall_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_broader_gemma_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_broader_gemma_validation_policy_area_thinking_hard_death",
        ],
        request_count=135,
        reason="diagnostic validation-only scout over current zero-F1 death-city rows with nonempty validation labels",
    ),
    "stock_direct": QueueJob(
        name="stock_direct",
        pack=ROOT / "runs/api_smoke/scads_20260626_stock_validation_packs/stock_direct_val_s1.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_stock_validation_packs/stock_direct_val_s1.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_stock_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_stock_validation_policy",
        ],
        request_count=100,
        reason="moderate stock headroom; full validation stock direct prompt",
    ),
    "stock_nullable": QueueJob(
        name="stock_nullable",
        pack=ROOT / "runs/api_smoke/scads_20260626_stock_validation_packs/stock_nullable_val_s1.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_stock_validation_packs/stock_nullable_val_s1.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_stock_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_stock_validation_policy",
        ],
        request_count=100,
        reason="moderate stock headroom; full validation stock abstention prompt",
    ),
    "stock_hard_direct": QueueJob(
        name="stock_hard_direct",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_stock_hard_scout/stock_zero_f1_direct_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_stock_hard_scout/stock_zero_f1_direct_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_stock_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_stock_validation_policy_area_thinking_hard_stock",
        ],
        request_count=51,
        reason="diagnostic validation-only scout over current zero-F1 stock-exchange rows with nonempty validation labels",
    ),
    "stock_hard_nullable": QueueJob(
        name="stock_hard_nullable",
        pack=ROOT / "runs/api_smoke/scads_20260626_area_thinking_stock_hard_scout/stock_zero_f1_nullable_val_s3.pack.jsonl",
        responses=ROOT / "runs/api_smoke/scads_20260626_area_thinking_stock_hard_scout/stock_zero_f1_nullable_val_s3.responses.jsonl",
        evaluator=[
            sys.executable,
            "scripts/sweep_stock_validation_policy.py",
            "--baseline",
            str(BASELINE.relative_to(ROOT)),
            "--gold",
            "data/val.jsonl",
            "--output-dir",
            "runs/api_smoke/scads_20260626_stock_validation_policy_area_thinking_hard_stock",
        ],
        request_count=51,
        reason="diagnostic validation-only scout over current zero-F1 stock-exchange rows with nonempty validation labels",
    ),
}


PHASES = {
    "border_hard_scout": ["border_hard_direct", "border_hard_consensus"],
    "award_precision": ["award", "award_institutional"],
    "capacity_first": ["capacity_context", "capacity_official"],
    "capacity_fewshot_recheck": ["capacity_context_fewshot3"],
    "capacity_precision_recall": ["capacity_precision_recall"],
    "capacity_hard_scout": ["capacity_hard_precision_recall", "capacity_hard_official"],
    "capacity_choice_recheck": ["capacity_choice"],
    "cheap_weak_relation_scout": ["award", "area"],
    "area_full_recheck": ["area_full"],
    "area_single_s3_recheck": ["area_single_s3_recheck"],
    "area_precision_recall": ["area_precision_recall"],
    "area_hard_scout": ["area_hard_precision_recall", "area_hard_single"],
    "death_recall": ["death"],
    "death_precision_recall": ["death_precision_recall"],
    "death_place_recall_recheck": ["death_place_recall_fewshot2"],
    "death_hard_scout": ["death_hard_precision_recall", "death_hard_strict", "death_hard_place_recall"],
    "stock_low_priority": ["stock_direct", "stock_nullable"],
    "stock_hard_scout": ["stock_hard_direct", "stock_hard_nullable"],
    "all": list(JOBS),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_manifest(pack: Path) -> dict[str, Any]:
    manifest = pack.with_suffix(".manifest.json")
    if not manifest.exists():
        raise SystemExit(f"Missing manifest for {pack}: {manifest}")
    return json.loads(manifest.read_text(encoding="utf-8"))


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_job(job: QueueJob) -> dict[str, Any]:
    if not job.pack.exists():
        raise SystemExit(f"Missing prompt pack: {job.pack}")
    manifest = read_manifest(job.pack)
    manifest_input = str(manifest.get("input", ""))
    manifest_output = str(manifest.get("output", ""))
    joined = f"{job.pack} {manifest_input} {manifest_output}".lower()
    if "test" in joined:
        raise SystemExit(f"Refusing to run non-validation pack for {job.name}: {joined}")
    if manifest.get("model") != "google/gemma-4-31B-it":
        raise SystemExit(f"Unexpected model in {job.name} manifest: {manifest.get('model')}")
    if int(manifest.get("request_count") or 0) != job.request_count:
        raise SystemExit(
            f"Unexpected request_count for {job.name}: {manifest.get('request_count')} != {job.request_count}"
        )
    pack_rows = read_jsonl(job.pack)
    if len(pack_rows) != job.request_count:
        raise SystemExit(f"Pack row count mismatch for {job.name}: {len(pack_rows)} != {job.request_count}")
    completed_ids = {
        row.get("request_id")
        for row in read_jsonl(job.responses)
        if isinstance(row.get("request_id"), str) and not row.get("error")
    }
    pack_ids = {row.get("request_id") for row in pack_rows}
    return {
        "name": job.name,
        "pack": str(job.pack.relative_to(ROOT)),
        "pack_sha256": sha256(job.pack),
        "responses": str(job.responses.relative_to(ROOT)),
        "responses_sha256": sha256(job.responses),
        "request_count": job.request_count,
        "completed_responses": len(completed_ids & pack_ids),
        "remaining_responses": job.request_count - len(completed_ids & pack_ids),
        "reason": job.reason,
        "manifest": manifest,
    }


def run_command(command: list[str], *, dry_run: bool) -> dict[str, Any]:
    if dry_run:
        return {"command": command, "status": "dry_run"}
    completed = subprocess.run(command, cwd=ROOT, check=True)
    return {"command": command, "status": "completed", "returncode": completed.returncode}


def run_job(job: QueueJob, *, execute: bool, evaluate_existing: bool, timeout: int, retries: int) -> dict[str, Any]:
    status = validate_job(job)
    dry_run = not execute
    response_command = [
        sys.executable,
        "scripts/run_openai_prompt_pack.py",
        str(job.pack.relative_to(ROOT)),
        "--output",
        str(job.responses.relative_to(ROOT)),
        "--resume",
        "--disable-fallbacks",
        "--timeout",
        str(timeout),
        "--retries",
        str(retries),
    ]

    commands = []
    should_run_endpoint = execute and status["remaining_responses"] > 0
    if dry_run or should_run_endpoint:
        commands.append(run_command(response_command, dry_run=dry_run))

    refreshed = validate_job(job)
    should_evaluate = dry_run or evaluate_existing or refreshed["remaining_responses"] == 0
    if should_evaluate:
        commands.append(run_command(job.evaluator, dry_run=dry_run))
    return {**refreshed, "commands": commands}


def selected_jobs(raw_jobs: str, phases: list[str]) -> list[str]:
    selected: list[str] = []
    if phases:
        unknown_phases = [phase for phase in phases if phase not in PHASES]
        if unknown_phases:
            raise SystemExit(f"Unknown phases: {', '.join(unknown_phases)}")
        for phase in phases:
            selected.extend(PHASES[phase])
    else:
        selected.extend(name.strip() for name in raw_jobs.split(",") if name.strip())

    unknown = [name for name in selected if name not in JOBS]
    if unknown:
        raise SystemExit(f"Unknown jobs: {', '.join(unknown)}")

    deduped: list[str] = []
    seen: set[str] = set()
    for name in selected:
        if name in seen:
            continue
        seen.add(name)
        deduped.append(name)
    return deduped


def rebase_evaluators(old_baseline: Path, new_baseline: Path) -> None:
    old_text = str(old_baseline.relative_to(ROOT))
    new_text = str(new_baseline.relative_to(ROOT))
    for job in JOBS.values():
        job.evaluator[:] = [new_text if token == old_text else token for token in job.evaluator]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="Actually call the configured endpoint.")
    parser.add_argument(
        "--evaluate-existing",
        action="store_true",
        help="Run evaluators even if responses are incomplete. Useful after manually completing files.",
    )
    parser.add_argument(
        "--jobs",
        default="border_hard_direct,border_hard_consensus,award,award_institutional,capacity_context,capacity_context_fewshot3,capacity_official,capacity_choice,capacity_precision_recall,capacity_hard_precision_recall,capacity_hard_official,area,area_full,area_single_s3_recheck,area_precision_recall,area_hard_precision_recall,area_hard_single,death,death_precision_recall,death_place_recall_fewshot2,death_hard_precision_recall,death_hard_strict,death_hard_place_recall,stock_direct,stock_nullable,stock_hard_direct,stock_hard_nullable",
        help="Comma-separated subset. Ignored when --phase is provided.",
    )
    parser.add_argument(
        "--phase",
        action="append",
        choices=sorted(PHASES),
        help="Run a recommended phase. Can be repeated. Phases: border_hard_scout, award_precision, capacity_first, capacity_fewshot_recheck, capacity_precision_recall, capacity_hard_scout, capacity_choice_recheck, cheap_weak_relation_scout, area_full_recheck, area_single_s3_recheck, area_precision_recall, area_hard_scout, death_recall, death_precision_recall, death_place_recall_recheck, death_hard_scout, stock_low_priority, stock_hard_scout, all.",
    )
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--report", type=Path, default=QUEUE_DIR / "validation_queue_report.json")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    args = parser.parse_args()

    baseline = args.baseline if args.baseline.is_absolute() else ROOT / args.baseline
    if not baseline.exists():
        raise SystemExit(f"Missing baseline: {baseline}")
    rebase_evaluators(BASELINE, baseline)

    selected = selected_jobs(args.jobs, args.phase or [])

    env_state = effective_env_state()
    if args.execute and (not env_state["effective_api_base_present"] or not env_state["effective_api_key_present"]):
        raise SystemExit("Set LMKBC_API_BASE/LMKBC_API_KEY, or set SCADS_API_KEY/SCADSAI_API_KEY before using --execute.")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "goal": "validation-only SCADS/Gemma queue for LM-KBC 0.70 push",
        "execute": args.execute,
        "env_state": env_state,
        "guardrail": "Only validation packs are hard-coded; hidden/test paths are rejected by validate_job.",
        "baseline": str(baseline.relative_to(ROOT)),
        "gold": str(GOLD.relative_to(ROOT)),
        "selected_phases": args.phase or [],
        "jobs": [],
    }
    for name in selected:
        report["jobs"].append(
            run_job(JOBS[name], execute=args.execute, evaluate_existing=args.evaluate_existing, timeout=args.timeout, retries=args.retries)
        )

    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "execute": args.execute, "jobs": selected}, indent=2))


if __name__ == "__main__":
    main()
