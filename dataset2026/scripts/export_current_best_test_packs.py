#!/usr/bin/env python3
"""Export all test prompt packs needed by the current best validation system."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST_INPUT = ROOT / "data" / "test.jsonl"
OUT_DIR = ROOT / "runs" / "submission_packs"

PACKS = [
    {
        "name": "test_qwen8b_borders_definition",
        "mode": "definition",
        "samples": "1",
        "few_shot": "0",
        "relations": "countryLandBordersCountry",
        "model": "mlx-community/Qwen3-8B-4bit",
        "temperature": "0",
        "max_tokens": "512",
    },
    {
        "name": "test_qwen8b_stock_definition",
        "mode": "definition",
        "samples": "1",
        "few_shot": "0",
        "relations": "companyTradesAtStockExchange",
        "model": "mlx-community/Qwen3-8B-4bit",
        "temperature": "0",
        "max_tokens": "384",
    },
    {
        "name": "test_qwen8b_stock_abstain",
        "mode": "nullable_abstain",
        "samples": "1",
        "few_shot": "0",
        "relations": "companyTradesAtStockExchange",
        "model": "mlx-community/Qwen3-8B-4bit",
        "temperature": "0",
        "max_tokens": "384",
    },
    {
        "name": "test_qwen14b_stock_definition",
        "mode": "definition",
        "samples": "1",
        "few_shot": "0",
        "relations": "companyTradesAtStockExchange",
        "model": "mlx-community/Qwen3-14B-4bit",
        "temperature": "0",
        "max_tokens": "384",
    },
    {
        "name": "test_qwen8b_area_description",
        "mode": "description",
        "samples": "1",
        "few_shot": "0",
        "relations": "hasArea",
        "model": "mlx-community/Qwen3-8B-4bit",
        "temperature": "0",
        "max_tokens": "256",
    },
    {
        "name": "test_qwen14b_area_description",
        "mode": "description",
        "samples": "1",
        "few_shot": "0",
        "relations": "hasArea",
        "model": "mlx-community/Qwen3-14B-4bit",
        "temperature": "0",
        "max_tokens": "256",
    },
    {
        "name": "test_qwen4b_capacity_definition",
        "mode": "definition",
        "samples": "1",
        "few_shot": "0",
        "relations": "hasCapacity",
        "model": "mlx-community/Qwen3-4B-4bit",
        "temperature": "0",
        "max_tokens": "256",
    },
    {
        "name": "test_qwen4b_deathcity_abstain_s5",
        "mode": "nullable_abstain",
        "samples": "5",
        "few_shot": "0",
        "relations": "personHasCityOfDeath",
        "model": "mlx-community/Qwen3-4B-4bit",
        "temperature": "0.7",
        "max_tokens": "384",
    },
    {
        "name": "test_qwen8b_deathcity_abstain_s5",
        "mode": "nullable_abstain",
        "samples": "5",
        "few_shot": "0",
        "relations": "personHasCityOfDeath",
        "model": "mlx-community/Qwen3-8B-4bit",
        "temperature": "0.7",
        "max_tokens": "256",
    },
    {
        "name": "test_qwen4b_awards_decompose_s5",
        "mode": "award_decompose",
        "samples": "5",
        "few_shot": "0",
        "relations": "awardWonBy",
        "model": "mlx-community/Qwen3-4B-4bit",
        "temperature": "0.7",
        "max_tokens": "2048",
    },
    {
        "name": "test_qwen8b_awards_concise",
        "mode": "award_concise",
        "samples": "1",
        "few_shot": "0",
        "relations": "awardWonBy",
        "model": "mlx-community/Qwen3-8B-4bit",
        "temperature": "0",
        "max_tokens": "512",
    },
    {
        "name": "test_qwen8b_awards_direct",
        "mode": "direct",
        "samples": "1",
        "few_shot": "0",
        "relations": "awardWonBy",
        "model": "mlx-community/Qwen3-8B-4bit",
        "temperature": "0",
        "max_tokens": "512",
    },
    {
        "name": "test_qwen14b_awards_concise_s3",
        "mode": "award_concise",
        "samples": "3",
        "few_shot": "0",
        "relations": "awardWonBy",
        "model": "mlx-community/Qwen3-14B-4bit",
        "temperature": "0.4",
        "max_tokens": "2048",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=TEST_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for pack in PACKS:
        output = args.output_dir / f"{pack['name']}.jsonl"
        command = [
            sys.executable,
            str(ROOT / "scripts" / "export_prompt_pack.py"),
            "--input",
            str(args.input),
            "--mode",
            pack["mode"],
            "--samples",
            pack["samples"],
            "--few-shot",
            pack["few_shot"],
            "--relations",
            pack["relations"],
            "--model",
            pack["model"],
            "--temperature",
            pack["temperature"],
            "--max-tokens",
            pack["max_tokens"],
            "--output",
            str(output),
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
