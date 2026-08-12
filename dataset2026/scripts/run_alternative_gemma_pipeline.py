#!/usr/bin/env python3
"""Build the legal Gemma-only alternative candidate from fresh or saved responses."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from analyze_final_gemma_ablations import assemble_variant
from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl
from numeric_support_count_sweep import apply_policy, source_values
from run_fresh_gemma_pipeline import (
    ROOT,
    deterministic_zip,
    export_packs,
    index,
    parse_responses,
    run_inference,
    sha256,
    validate_response_coverage,
)
from validate_final_candidate import validate_rows, validate_zip


POLICIES = {
    "awardWonBy": "award_concise",
    "companyTradesAtStockExchange": "stock_direct",
    "countryLandBordersCountry": "border_direct",
    "hasArea": "area_expanded",
    "hasCapacity": "capacity_final",
    "personHasCityOfDeath": "definition",
}

SUPPORT_POLICIES = {
    "hasArea": {
        "sources": ["area_numeric", "definition"],
        "tolerance": 0.2,
        "min_sources": 1,
        "min_total": 2,
    },
    "hasCapacity": {
        "sources": ["capacity_numeric", "capacity_context_fewshot3", "definition"],
        "tolerance": 0.33,
        "min_sources": 1,
        "min_total": 3,
    },
}

METHOD_PATH = ROOT / "reproduction" / "gemma31b_supported_v1" / "method.json"


def assemble(input_path: Path, pack_dir: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    inputs = read_jsonl(input_path)
    components = {
        name: index(parse_responses(pack_dir / f"{pack}.responses.jsonl"))
        for name, pack in {
            "definition": "definition",
            "award_concise": "award_concise",
            "stock_direct": "stock_direct",
            "border_direct": "border_direct",
            "area_numeric": "area_numeric",
            "capacity_numeric": "capacity_numeric",
            "capacity_context": "capacity_context_fewshot3",
        }.items()
    }
    rows = assemble_variant(inputs, components, POLICIES)
    changes: dict[str, list[dict]] = {}
    for relation, policy in SUPPORT_POLICIES.items():
        sources = [
            (source, pack_dir / f"{source}.responses.jsonl")
            for source in policy["sources"]
        ]
        rows, relation_changes = apply_policy(
            rows,
            relation,
            source_values(sources, relation),
            tolerance=policy["tolerance"],
            min_sources=policy["min_sources"],
            min_total=policy["min_total"],
            mode="fallback_original",
        )
        changes[relation] = relation_changes
    return rows, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional explicit split or subset input; defaults to data/val.jsonl or data/test.jsonl.",
    )
    parser.add_argument(
        "--train",
        type=Path,
        help="Optional released-train file used for demonstrations; defaults to data/train.jsonl.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--responses-dir", type=Path)
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    method = json.loads(METHOD_PATH.read_text(encoding="utf-8"))
    input_path = (args.input or ROOT / "data" / ("val.jsonl" if args.split == "validation" else "test.jsonl")).resolve()
    train_path = (args.train or ROOT / "data" / "train.jsonl").resolve()
    output_dir = args.output_dir.resolve()
    pack_dir = output_dir / "packs"
    output_dir.mkdir(parents=True, exist_ok=True)
    export_packs(method, input_path, pack_dir, train_path)

    if args.responses_dir:
        for spec in method["packs"]:
            source = args.responses_dir / f"{spec['id']}.responses.jsonl"
            if not source.exists():
                raise SystemExit(f"Missing archived response: {source}")
            shutil.copyfile(source, pack_dir / source.name)
    elif not args.skip_inference:
        run_inference(method, pack_dir)

    response_audit = validate_response_coverage(method, pack_dir)
    rows, changes = assemble(input_path, pack_dir)
    predictions = output_dir / "predictions.jsonl"
    write_jsonl(predictions, rows)
    submission_zip = output_dir / "submission.zip"
    deterministic_zip(predictions, submission_zip)

    structure = validate_rows(predictions, input_path)
    validate_zip(submission_zip, predictions)
    report = {
        "system_id": "lmkbc2026-gemma31b-supported-v1",
        "split": args.split,
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "train": str(train_path),
        "train_sha256": sha256(train_path),
        "model": method["model"],
        "policies": POLICIES,
        "support_policies": SUPPORT_POLICIES,
        "support_changes": {key: len(value) for key, value in changes.items()},
        "response_audit": response_audit,
        "structure": structure,
        "predictions": str(predictions),
        "predictions_sha256": sha256(predictions),
        "submission_zip": str(submission_zip),
        "submission_zip_sha256": sha256(submission_zip),
    }
    if args.split == "validation":
        report["metrics"] = evaluate_matching_predictions(rows, read_jsonl(input_path))
    (output_dir / "reconstruction_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )
    (output_dir / "support_changes.json").write_text(
        json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
