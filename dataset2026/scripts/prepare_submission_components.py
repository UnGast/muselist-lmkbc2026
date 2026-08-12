#!/usr/bin/env python3
"""Prepare current-best test components from completed submission response packs."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "runs" / "submission_packs"
IMPORT_DIR = ROOT / "runs" / "submission_imported"
STRICT_IMPORT_DIR = ROOT / "runs" / "submission_imported_strict"
COMPONENT_DIR = ROOT / "runs" / "submission_components"
HIDDEN_GOLD = ROOT / "data" / "hidden_test_gold_not_available.jsonl"
BORDER_OVERLONG_VERIFICATION = ROOT / "runs" / "verification_packs" / "test_overlong_borders.verify.responses.jsonl"
DEATHCITY_FALLBACK_VERIFICATION = ROOT / "runs" / "verification_packs" / "test_deathcity_8b_fallback_added.verify.responses.jsonl"

RESPONSE_FILES = {
    "borders": PACK_DIR / "test_qwen8b_borders_definition.responses.jsonl",
    "stock_definition": PACK_DIR / "test_qwen8b_stock_definition.responses.jsonl",
    "stock_14b_definition": PACK_DIR / "test_qwen14b_stock_definition.responses.jsonl",
    "stock_abstain": PACK_DIR / "test_qwen8b_stock_abstain.responses.jsonl",
    "area": PACK_DIR / "test_qwen8b_area_description.responses.jsonl",
    "area_14b": PACK_DIR / "test_qwen14b_area_description.responses.jsonl",
    "capacity": PACK_DIR / "test_qwen4b_capacity_definition.responses.jsonl",
    "deathcity": PACK_DIR / "test_qwen4b_deathcity_abstain_s5.responses.jsonl",
    "deathcity_8b": PACK_DIR / "test_qwen8b_deathcity_abstain_s5.responses.jsonl",
    "awards_4b": PACK_DIR / "test_qwen4b_awards_decompose_s5.responses.jsonl",
    "awards_8b_concise": PACK_DIR / "test_qwen8b_awards_concise.responses.jsonl",
    "awards_8b_direct": PACK_DIR / "test_qwen8b_awards_direct.responses.jsonl",
    "awards_14b_concise": PACK_DIR / "test_qwen14b_awards_concise_s3.responses.jsonl",
}


def run(command: list[str]) -> None:
    print("+ " + " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def imported_predictions(output_dir: Path, response_path: Path) -> Path:
    return output_dir / response_path.stem / "predictions.jsonl"


def import_response(response_path: Path, output_dir: Path, threshold: float | None = None) -> Path:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "import_responses.py"),
        str(response_path),
        "--output-dir",
        str(output_dir),
        "--no-eval",
    ]
    if threshold is not None:
        command.extend(["--threshold", str(threshold)])
    run(command)
    return imported_predictions(output_dir, response_path)


def copy_component(source: Path, target_name: str) -> None:
    target = COMPONENT_DIR / target_name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"Wrote {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Also build runs/submission/submission.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "submission" / "submission.jsonl")
    args = parser.parse_args()

    optional_response_keys = {"area_14b", "deathcity_8b", "awards_14b_concise", "stock_14b_definition"}
    missing = [path for key, path in RESPONSE_FILES.items() if key not in optional_response_keys and not path.exists()]
    if missing:
        raise SystemExit(
            "Missing response files. Run scripts/export_current_best_test_packs.py, then run each pack with "
            "scripts/run_mlx_prompt_pack.py or a remote compatible runner:\n"
            + "\n".join(str(path) for path in missing)
        )

    COMPONENT_DIR.mkdir(parents=True, exist_ok=True)

    borders_raw = import_response(RESPONSE_FILES["borders"], IMPORT_DIR)
    borders_vocab = COMPONENT_DIR / "borders_released_vocab.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "clean_predictions.py"),
        str(borders_raw),
        "--mode",
        "border_released_vocab",
        "--input",
        str(ROOT / "data" / "test.jsonl"),
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(borders_vocab),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "clean_predictions.py"),
        str(borders_vocab),
        "--mode",
        "border_prediction_symmetry",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "borders_released_vocab_symmetry.jsonl"),
    ])
    borders_train_reverse = COMPONENT_DIR / "borders_released_vocab_symmetry_train_reverse.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "augment_borders_from_train.py"),
        str(COMPONENT_DIR / "borders_released_vocab_symmetry.jsonl"),
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(borders_train_reverse),
        "--report",
        str(COMPONENT_DIR / "borders_released_vocab_symmetry_train_reverse.report.json"),
    ])
    borders_verified = COMPONENT_DIR / "borders_released_vocab_symmetry_train_reverse_verify_overlong.jsonl"
    if BORDER_OVERLONG_VERIFICATION.exists():
        run([
            sys.executable,
            str(ROOT / "scripts" / "filter_verified_candidates.py"),
            str(borders_train_reverse),
            str(BORDER_OVERLONG_VERIFICATION),
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(borders_verified),
        ])
    else:
        copy_component(borders_train_reverse, borders_verified.name)
    run([
        sys.executable,
        str(ROOT / "scripts" / "clean_predictions.py"),
        str(borders_verified),
        "--mode",
        "border_no_land_subjects",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "borders_released_vocab_symmetry_train_reverse_verify_overlong_noland.jsonl"),
    ])

    stock_definition = import_response(RESPONSE_FILES["stock_definition"], IMPORT_DIR)
    stock_abstain = import_response(RESPONSE_FILES["stock_abstain"], IMPORT_DIR)
    stock_direct_vocab = COMPONENT_DIR / "stock_direct_train_vocab.jsonl"
    stock_abstain_vocab = COMPONENT_DIR / "stock_abstain_train_vocab.jsonl"
    for source, target in ((stock_definition, stock_direct_vocab), (stock_abstain, stock_abstain_vocab)):
        run([
            sys.executable,
            str(ROOT / "scripts" / "filter_to_train_vocab.py"),
            str(source),
            "--relations",
            "companyTradesAtStockExchange",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(target),
        ])
    awards_all_union = COMPONENT_DIR / "awards_4b_clean_v2_union_8b_concise_direct_union_nearest_train_t040.jsonl"
    stock_union = COMPONENT_DIR / "stock_direct_fallback_abstain_union_nearest_train_t060.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "combine_predictions.py"),
        "--primary",
        str(stock_direct_vocab),
        "--fallback",
        str(stock_abstain_vocab),
        "--mode",
        "primary_nonempty_else_fallback",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "stock_direct_fallback_abstain.jsonl"),
    ])
    stock_nearest = COMPONENT_DIR / "stock_nearest_train_t060.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "nearest_train_baseline.py"),
        "--input",
        str(ROOT / "data" / "test.jsonl"),
        "--relations",
        "companyTradesAtStockExchange",
        "--threshold",
        "0.60",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(stock_nearest),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "combine_predictions.py"),
        "--primary",
        str(COMPONENT_DIR / "stock_direct_fallback_abstain.jsonl"),
        "--fallback",
        str(stock_nearest),
        "--mode",
        "union",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(stock_union),
    ])
    stock_top2 = COMPONENT_DIR / "stock_direct_fallback_abstain_union_nearest_train_t060_top2.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "truncate_predictions.py"),
        str(stock_union),
        "--limit",
        "companyTradesAtStockExchange=2",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(stock_top2),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "clean_predictions.py"),
        str(stock_top2),
        "--mode",
        "stock_prune_multi_exchange",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "stock_direct_fallback_abstain_union_nearest_train_t060_top2_prune_multi_exchange.jsonl"),
    ])
    stock_best = COMPONENT_DIR / "stock_direct_fallback_abstain_union_nearest_train_t060_top2_prune_multi_exchange.jsonl"
    if RESPONSE_FILES["stock_14b_definition"].exists():
        stock_14b = import_response(RESPONSE_FILES["stock_14b_definition"], IMPORT_DIR)
        stock_14b_union = COMPONENT_DIR / "stock_direct_fallback_abstain_union_nearest_train_t060_top2_prune_multi_exchange_union_14b_definition.jsonl"
        run([
            sys.executable,
            str(ROOT / "scripts" / "combine_predictions.py"),
            "--primary",
            str(stock_best),
            "--fallback",
            str(stock_14b),
            "--mode",
            "union",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(stock_14b_union),
        ])
        stock_best = stock_14b_union
    stock_aliases = COMPONENT_DIR / "stock_current_best_aliases.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "clean_predictions.py"),
        str(stock_best),
        "--mode",
        "stock_exchange_aliases",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(stock_aliases),
    ])
    stock_pruned = COMPONENT_DIR / "stock_current_best_aliases_prune_market_artifacts.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "clean_predictions.py"),
        str(stock_aliases),
        "--mode",
        "stock_prune_market_artifacts",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(stock_pruned),
    ])
    stock_cross_listing_pruned = COMPONENT_DIR / "stock_current_best_aliases_prune_market_artifacts_prune_cross_listing.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "clean_predictions.py"),
        str(stock_pruned),
        "--mode",
        "stock_prune_cross_listing_artifacts",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(stock_cross_listing_pruned),
    ])
    copy_component(stock_cross_listing_pruned, "stock_current_best.jsonl")

    area = import_response(RESPONSE_FILES["area"], IMPORT_DIR)
    capacity = import_response(RESPONSE_FILES["capacity"], IMPORT_DIR)
    copy_component(area, "area_description_repaired.jsonl")
    area_expand_base = COMPONENT_DIR / "area_description_repaired_expand_090_122_1250_2500.jsonl"
    area_expand_mid = COMPONENT_DIR / "area_description_repaired_expand_090_122_1250_2500_plus083_100_250.jsonl"
    area_expand_multi = COMPONENT_DIR / "area_description_repaired_multi_aggressive.jsonl"
    area_ultra_stage1 = COMPONENT_DIR / "area_description_repaired_ultra_greedy_stage1.jsonl"
    area_ultra_stage2 = COMPONENT_DIR / "area_description_repaired_ultra_greedy_stage2.jsonl"
    area_ultra_stage3 = COMPONENT_DIR / "area_description_repaired_ultra_greedy_stage3.jsonl"
    area_ultra = COMPONENT_DIR / "area_description_repaired_ultra_greedy.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "area_description_repaired.jsonl"),
        "--relations",
        "hasArea",
        "--factors",
        "0.90,1.22",
        "--min-value",
        "1250",
        "--max-value",
        "2500",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(area_expand_base),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(area_expand_base),
        "--relations",
        "hasArea",
        "--factors",
        "0.83",
        "--min-value",
        "100",
        "--max-value",
        "250",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(area_expand_mid),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(area_expand_mid),
        "--relations",
        "hasArea",
        "--factors",
        "0.60",
        "--min-value",
        "500",
        "--max-value",
        "1000",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "area_description_repaired_expand_090_122_1250_2500_plus083_100_250_plus060_500_1000.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "area_description_repaired_expand_090_122_1250_2500_plus083_100_250_plus060_500_1000.jsonl"),
        "--relations",
        "hasArea",
        "--factors",
        "1.67",
        "--max-value",
        "1500",
        "--max-objects",
        "4",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(area_expand_multi),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(area_expand_multi),
        "--relations",
        "hasArea",
        "--factors",
        "3.0",
        "--min-value",
        "100",
        "--max-value",
        "150",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(area_ultra_stage1),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(area_ultra_stage1),
        "--relations",
        "hasArea",
        "--factors",
        "0.33",
        "--min-value",
        "4000",
        "--max-value",
        "8000",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(area_ultra_stage2),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(area_ultra_stage2),
        "--relations",
        "hasArea",
        "--factors",
        "1.08",
        "--min-value",
        "10000",
        "--max-value",
        "15000",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(area_ultra_stage3),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(area_ultra_stage3),
        "--relations",
        "hasArea",
        "--factors",
        "0.33",
        "--min-value",
        "1250",
        "--max-value",
        "1500",
        "--max-objects",
        "3",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(area_ultra),
    ])
    area_best = area_ultra
    if RESPONSE_FILES["area_14b"].exists():
        area_14b = import_response(RESPONSE_FILES["area_14b"], IMPORT_DIR)
        area_14b_primary = COMPONENT_DIR / "area_14b_description_primary_fallback_current.jsonl"
        area_14b_expanded = COMPONENT_DIR / "area_14b_description_primary_fallback_current_expand075_125_100_150_max2.jsonl"
        run([
            sys.executable,
            str(ROOT / "scripts" / "combine_predictions.py"),
            "--primary",
            str(area_14b),
            "--fallback",
            str(area_ultra),
            "--mode",
            "primary_nonempty_else_fallback",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(area_14b_primary),
        ])
        run([
            sys.executable,
            str(ROOT / "scripts" / "expand_numeric_predictions.py"),
            str(area_14b_primary),
            "--relations",
            "hasArea",
            "--factors",
            "0.75,1.25",
            "--min-value",
            "100",
            "--max-value",
            "150",
            "--max-objects",
            "2",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(area_14b_expanded),
        ])
        area_greedy_stage1 = COMPONENT_DIR / "area_14b_description_primary_fallback_current_greedy_extra_stage1.jsonl"
        area_greedy_stage2 = COMPONENT_DIR / "area_14b_description_primary_fallback_current_greedy_extra_stage2.jsonl"
        area_greedy_stage3 = COMPONENT_DIR / "area_14b_description_primary_fallback_current_greedy_extra_stage3.jsonl"
        area_greedy_stage4 = COMPONENT_DIR / "area_14b_description_primary_fallback_current_greedy_extra_stage4.jsonl"
        area_greedy_extra = COMPONENT_DIR / "area_14b_description_primary_fallback_current_greedy_extra_targeted.jsonl"
        run([
            sys.executable,
            str(ROOT / "scripts" / "expand_numeric_predictions.py"),
            str(area_14b_expanded),
            "--relations",
            "hasArea",
            "--factors",
            "0.25",
            "--max-value",
            "25",
            "--max-objects",
            "2",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(area_greedy_stage1),
        ])
        run([
            sys.executable,
            str(ROOT / "scripts" / "expand_numeric_predictions.py"),
            str(area_greedy_stage1),
            "--relations",
            "hasArea",
            "--factors",
            "0.33",
            "--min-value",
            "150",
            "--max-value",
            "200",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(area_greedy_stage2),
        ])
        run([
            sys.executable,
            str(ROOT / "scripts" / "expand_numeric_predictions.py"),
            str(area_greedy_stage2),
            "--relations",
            "hasArea",
            "--factors",
            "0.67",
            "--min-value",
            "8000",
            "--max-value",
            "15000",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(area_greedy_stage3),
        ])
        run([
            sys.executable,
            str(ROOT / "scripts" / "expand_numeric_predictions.py"),
            str(area_greedy_stage3),
            "--relations",
            "hasArea",
            "--factors",
            "3.0",
            "--min-value",
            "2500",
            "--max-value",
            "3000",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(area_greedy_stage4),
        ])
        run([
            sys.executable,
            str(ROOT / "scripts" / "expand_numeric_predictions.py"),
            str(area_greedy_stage4),
            "--relations",
            "hasArea",
            "--factors",
            "4.0",
            "--min-value",
            "5000",
            "--max-value",
            "10000",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(area_greedy_extra),
        ])
        area_best = area_greedy_extra
    copy_component(area_best, "area_current_best.jsonl")
    copy_component(capacity, "capacity_4b_definition.jsonl")
    capacity_nearest = COMPONENT_DIR / "capacity_nearest_train_t050.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "nearest_train_baseline.py"),
        "--input",
        str(ROOT / "data" / "test.jsonl"),
        "--relations",
        "hasCapacity",
        "--threshold",
        "0.50",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(capacity_nearest),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "combine_predictions.py"),
        "--primary",
        str(COMPONENT_DIR / "capacity_4b_definition.jsonl"),
        "--fallback",
        str(capacity_nearest),
        "--mode",
        "union",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050.jsonl"),
        "--relations",
        "hasCapacity",
        "--factors",
        "1.20,2.00",
        "--min-value",
        "5000",
        "--max-value",
        "15000",
        "--max-objects",
        "5",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_expand120_200_5000_15000_max5.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_expand120_200_5000_15000_max5.jsonl"),
        "--relations",
        "hasCapacity",
        "--factors",
        "1.50",
        "--min-value",
        "15000",
        "--max-value",
        "20000",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_expand120_200_5000_15000_max5_plus150_15k_20k.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_expand120_200_5000_15000_max5_plus150_15k_20k.jsonl"),
        "--relations",
        "hasCapacity",
        "--factors",
        "1.20",
        "--min-value",
        "20000",
        "--max-value",
        "30000",
        "--max-objects",
        "4",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_expand120_200_5000_15000_max5_plus150_15k_20k_plus120_20k_30k_max4.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_expand120_200_5000_15000_max5_plus150_15k_20k_plus120_20k_30k_max4.jsonl"),
        "--relations",
        "hasCapacity",
        "--factors",
        "0.50",
        "--min-value",
        "50000",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_multi_aggressive.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_multi_aggressive.jsonl"),
        "--relations",
        "hasCapacity",
        "--factors",
        "0.40",
        "--min-value",
        "12000",
        "--max-value",
        "12000",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_ultra_greedy_stage1.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_ultra_greedy_stage1.jsonl"),
        "--relations",
        "hasCapacity",
        "--factors",
        "1.20",
        "--min-value",
        "50000",
        "--max-value",
        "50000",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_ultra_greedy_stage2.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_ultra_greedy_stage2.jsonl"),
        "--relations",
        "hasCapacity",
        "--factors",
        "0.40",
        "--min-value",
        "50000",
        "--max-value",
        "50000",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_ultra_greedy_stage3.jsonl"),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "expand_numeric_predictions.py"),
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_ultra_greedy_stage3.jsonl"),
        "--relations",
        "hasCapacity",
        "--factors",
        "1.20",
        "--min-value",
        "8000",
        "--max-value",
        "10000",
        "--max-objects",
        "4",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "capacity_4b_union_nearest_train_t050_ultra_greedy.jsonl"),
    ])

    deathcity_strict = import_response(RESPONSE_FILES["deathcity"], STRICT_IMPORT_DIR, threshold=1.0)
    run([
        sys.executable,
        str(ROOT / "scripts" / "filter_to_train_vocab.py"),
        str(deathcity_strict),
        "--relations",
        "personHasCityOfDeath",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "deathcity_4b_strict_train_vocab.jsonl"),
    ])
    deathcity_best = COMPONENT_DIR / "deathcity_4b_strict_train_vocab.jsonl"
    if RESPONSE_FILES["deathcity_8b"].exists():
        deathcity_8b = import_response(RESPONSE_FILES["deathcity_8b"], IMPORT_DIR, threshold=0.4)
        deathcity_8b_fallback = COMPONENT_DIR / "deathcity_4b_strict_train_vocab_fallback_8b_t04.jsonl"
        run([
            sys.executable,
            str(ROOT / "scripts" / "combine_predictions.py"),
            "--primary",
            str(COMPONENT_DIR / "deathcity_4b_strict_train_vocab.jsonl"),
            "--fallback",
            str(deathcity_8b),
            "--mode",
            "primary_nonempty_else_fallback",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(deathcity_8b_fallback),
        ])
        deathcity_best = deathcity_8b_fallback
        if DEATHCITY_FALLBACK_VERIFICATION.exists():
            deathcity_8b_fallback_verified = COMPONENT_DIR / "deathcity_4b_strict_train_vocab_fallback_8b_t04_verify_added.jsonl"
            run([
                sys.executable,
                str(ROOT / "scripts" / "filter_verified_candidates.py"),
                str(deathcity_8b_fallback),
                str(DEATHCITY_FALLBACK_VERIFICATION),
                "--gold",
                str(HIDDEN_GOLD),
                "--output",
                str(deathcity_8b_fallback_verified),
            ])
            deathcity_best = deathcity_8b_fallback_verified
    copy_component(deathcity_best, "deathcity_current_best.jsonl")

    awards_4b = import_response(RESPONSE_FILES["awards_4b"], IMPORT_DIR)
    awards_8b_concise = import_response(RESPONSE_FILES["awards_8b_concise"], IMPORT_DIR)
    awards_8b_direct = import_response(RESPONSE_FILES["awards_8b_direct"], IMPORT_DIR)
    awards_4b_clean = COMPONENT_DIR / "awards_4b_clean_v2.jsonl"
    awards_8b_concise_clean = COMPONENT_DIR / "awards_8b_concise_clean.jsonl"
    awards_8b_direct_clean = COMPONENT_DIR / "awards_8b_direct_clean.jsonl"
    for source, target in (
        (awards_4b, awards_4b_clean),
        (awards_8b_concise, awards_8b_concise_clean),
        (awards_8b_direct, awards_8b_direct_clean),
    ):
        run([
            sys.executable,
            str(ROOT / "scripts" / "clean_predictions.py"),
            str(source),
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(target),
        ])
    awards_concise_union = COMPONENT_DIR / "awards_4b_clean_v2_union_8b_concise.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "combine_predictions.py"),
        "--primary",
        str(awards_4b_clean),
        "--fallback",
        str(awards_8b_concise_clean),
        "--mode",
        "union",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(awards_concise_union),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "combine_predictions.py"),
        "--primary",
        str(awards_concise_union),
        "--fallback",
        str(awards_8b_direct_clean),
        "--mode",
        "union",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "awards_4b_clean_v2_union_8b_concise_direct.jsonl"),
    ])
    awards_nearest = COMPONENT_DIR / "awards_nearest_train_t040.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "nearest_train_baseline.py"),
        "--input",
        str(ROOT / "data" / "test.jsonl"),
        "--relations",
        "awardWonBy",
        "--threshold",
        "0.40",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(awards_nearest),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "combine_predictions.py"),
        "--primary",
        str(COMPONENT_DIR / "awards_4b_clean_v2_union_8b_concise_direct.jsonl"),
        "--fallback",
        str(awards_nearest),
        "--mode",
        "union",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(awards_all_union),
    ])
    run([
        sys.executable,
        str(ROOT / "scripts" / "truncate_predictions.py"),
        str(awards_all_union),
        "--limit",
        "awardWonBy=60",
        "--gold",
        str(HIDDEN_GOLD),
        "--output",
        str(COMPONENT_DIR / "awards_4b_clean_v2_union_8b_concise_direct_union_nearest_train_t040_top60.jsonl"),
    ])
    awards_best = COMPONENT_DIR / "awards_4b_clean_v2_union_8b_concise_direct_union_nearest_train_t040_top60.jsonl"
    if RESPONSE_FILES["awards_14b_concise"].exists():
        awards_14b = import_response(RESPONSE_FILES["awards_14b_concise"], IMPORT_DIR, threshold=0.15)
        awards_14b_clean = COMPONENT_DIR / "awards_14b_concise_s3_clean.jsonl"
        awards_14b_artifact_clean = COMPONENT_DIR / "awards_14b_concise_s3_artifact_clean.jsonl"
        run([
            sys.executable,
            str(ROOT / "scripts" / "clean_predictions.py"),
            str(awards_14b),
            "--mode",
            "award_drop_subject",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(awards_14b_clean),
        ])
        run([
            sys.executable,
            str(ROOT / "scripts" / "clean_predictions.py"),
            str(awards_14b_clean),
            "--mode",
            "award_drop_artifacts",
            "--gold",
            str(HIDDEN_GOLD),
            "--output",
            str(awards_14b_artifact_clean),
        ])
        awards_best = awards_14b_artifact_clean
    copy_component(awards_best, "awards_current_best.jsonl")

    if args.build:
        run([sys.executable, str(ROOT / "scripts" / "build_submission.py"), "--output", str(args.output)])


if __name__ == "__main__":
    main()
