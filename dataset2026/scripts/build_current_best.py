#!/usr/bin/env python3
"""Build the current best validation candidate from saved components."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

COMPONENTS = {
    "default": ROOT / "runs" / "merged" / "mixed8b_borders_stock_clean_awards_plus4b_rest.jsonl",
    "awardWonBy": ROOT / "runs" / "imported" / "mlx_qwen14b_awards_concise_s3_t015" / "predictions_artifact_clean.jsonl",
    "companyTradesAtStockExchange": ROOT / "runs" / "combined" / "stock_current_union_14b_definition_full_aliases_prune_market_artifacts_prune_cross_listing.jsonl",
    "countryLandBordersCountry": ROOT / "runs" / "combined" / "borders_8b_vocab_symmetry_train_reverse_verify_overlong_noland.jsonl",
    "hasArea": ROOT / "runs" / "numeric_expanded" / "area_14b_primary_fallback_current_manual_best_greedy_extra_targeted.jsonl",
    "hasCapacity": ROOT / "runs" / "numeric_expanded" / "capacity_union_ultra_greedy.jsonl",
    "personHasCityOfDeath": ROOT / "runs" / "combined" / "deathcity_4b_t10_train_vocab_fallback_8b_t04_verify_added.jsonl",
}

DEFAULT_OUTPUT = (
    ROOT
    / "runs"
    / "merged"
    / "mixed8b_borders_noland_stock14b_aliases_prunemarket_crosslisting_area14b_greedy_extra_targeted_capacity_ultra_award14b_artifactclean_deathcity8b_fallback.jsonl"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    missing = [str(path) for path in COMPONENTS.values() if not path.exists()]
    if missing:
        raise SystemExit("Missing required component files:\n" + "\n".join(missing))

    command = [
        sys.executable,
        str(ROOT / "scripts" / "merge_predictions.py"),
        "--default",
        str(COMPONENTS["default"]),
        "--output",
        str(args.output),
    ]
    for relation in sorted(key for key in COMPONENTS if key != "default"):
        command.extend(["--relation", f"{relation}={COMPONENTS[relation]}"])

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
