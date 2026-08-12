#!/usr/bin/env python3
"""Build a submission JSONL from processed current-best test components."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

COMPONENTS = {
    "awardWonBy": ROOT / "runs" / "submission_components" / "awards_current_best.jsonl",
    "companyTradesAtStockExchange": ROOT / "runs" / "submission_components" / "stock_current_best.jsonl",
    "countryLandBordersCountry": ROOT / "runs" / "submission_components" / "borders_released_vocab_symmetry_train_reverse_verify_overlong_noland.jsonl",
    "hasArea": ROOT / "runs" / "submission_components" / "area_current_best.jsonl",
    "hasCapacity": ROOT / "runs" / "submission_components" / "capacity_4b_union_nearest_train_t050_ultra_greedy.jsonl",
    "personHasCityOfDeath": ROOT / "runs" / "submission_components" / "deathcity_current_best.jsonl",
}


def ensure_empty_default(input_path: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open() as handle, output_path.open("w") as out:
        for line in handle:
            row = json.loads(line)
            out.write(json.dumps({
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "ObjectEntities": [],
            }, ensure_ascii=False) + "\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "test.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "submission" / "submission.jsonl")
    args = parser.parse_args()

    missing = [str(path) for path in COMPONENTS.values() if not path.exists()]
    if missing:
        raise SystemExit(
            "Missing processed test component files. Run scripts/prepare_submission_components.py first:\n"
            + "\n".join(missing)
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    empty_default = ensure_empty_default(args.input, ROOT / "runs" / "submission_components" / "empty_test.jsonl")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "merge_predictions.py"),
        "--default",
        str(empty_default),
        "--input",
        str(args.input),
        "--gold",
        str(ROOT / "data" / "hidden_test_gold_not_available.jsonl"),
        "--output",
        str(args.output),
    ]
    for relation in sorted(COMPONENTS):
        command.extend(["--relation", f"{relation}={COMPONENTS[relation]}"])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
