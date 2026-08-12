#!/usr/bin/env python3
"""Run or reconstruct the promoted Muse Glimmer v5 LM-KBC pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import run_fresh_muse_pipeline as v4
from import_award_year_anchored import extract as extract_year_candidates
from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    normalize_string,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)
from validate_final_candidate import validate_rows, validate_zip


ROOT = Path(__file__).resolve().parents[1]
MODEL = "meta/muse-glimmer-30b"
SYSTEM_ID = "lmkbc2026-muse-glimmer30b-august-v5-evidence-unions"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def component_runner_command(
    pack: Path,
    output: Path,
    temperature: float,
    top_p: float,
    max_tokens: int,
    workers: int,
) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts" / "run_openai_prompt_pack.py"),
        str(pack),
        "--output", str(output),
        "--model", MODEL,
        "--temperature", str(temperature),
        "--top-p", str(top_p),
        "--reasoning-effort", "low",
        "--max-tokens", str(max_tokens),
        "--timeout", "360",
        "--retries", "2",
        "--retry-sleep", "4",
        "--workers", str(workers),
        "--continue-on-error",
        "--disable-fallbacks",
        "--no-provider-fallbacks",
    ]


def run_component(
    pack: Path,
    output: Path,
    temperature: float,
    top_p: float,
    max_tokens: int,
    workers: int,
) -> None:
    env = os.environ.copy()
    primary = output.with_name(f"{output.stem}.primary.jsonl")
    retry_pack = output.with_name(f"{output.stem}.retry.pack.jsonl")
    retry_response = output.with_name(f"{output.stem}.retry.responses.jsonl")
    run(component_runner_command(pack, primary, temperature, top_p, max_tokens, workers), env)
    run([
        sys.executable,
        str(ROOT / "scripts" / "reconcile_prompt_responses.py"),
        "--pack", str(pack),
        "--primary", str(primary),
        "--retry-pack-output", str(retry_pack),
    ])
    retry_rows = read_jsonl(retry_pack)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "reconcile_prompt_responses.py"),
        "--pack", str(pack),
        "--primary", str(primary),
        "--retry-pack-output", str(output.with_name(f"{output.stem}.retry_remaining.pack.jsonl")),
        "--merged-output", str(output),
        "--fill-missing-empty",
    ]
    if retry_rows:
        run(component_runner_command(retry_pack, retry_response, temperature, top_p, max_tokens, workers), env)
        command.extend(["--retry-response", str(retry_response)])
    run(command)


def load_archived_response(source_dir: Path, name: str, output_dir: Path) -> Path:
    source = source_dir / f"{name}.responses.jsonl"
    if not source.exists():
        raise SystemExit(f"Missing archived response file: {source}")
    destination = output_dir / source.name
    destination.write_bytes(source.read_bytes())
    return destination


def award_year_values(path: Path) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    for row in read_jsonl(path):
        grouped[(str(row["SubjectEntity"]), str(row["Relation"]))].append(
            extract_year_candidates(raw_content(row))
        )
    result = {}
    for key, samples in grouped.items():
        counts: Counter[str] = Counter()
        display: dict[str, str] = {}
        for sample in samples:
            for value in sample:
                normalized = normalize_string(value)
                if normalized:
                    counts[normalized] += 1
                    display.setdefault(normalized, value)
        result[key] = [display[value] for value, _ in counts.most_common()]
    return result


def capacity_values(path: Path) -> dict[tuple[str, str], list[str]]:
    result = {}
    for row in read_jsonl(path):
        segment = final_answer_segment(raw_content(row))
        values = parse_object_list(segment)
        if not values:
            values = parse_numeric_candidates(segment)
        result[(str(row["SubjectEntity"]), str(row["Relation"]))] = values[:1]
    return result


def union_values(left: list[str], right: list[str], numeric: bool = False) -> list[str]:
    seen: set[str] = set()
    output = []
    for value in left + right:
        if numeric:
            numbers = parse_numeric_candidates(str(value))
            key = f"{float(numbers[0]):.12g}" if numbers else normalize_string(str(value))
        else:
            key = normalize_string(str(value))
        if key and key not in seen:
            seen.add(key)
            output.append(str(value))
    return output


def assemble_v5(
    input_path: Path,
    base_rows: list[dict[str, Any]],
    award_year: Path,
    capacity_counter: Path,
) -> list[dict[str, Any]]:
    base = {(str(row["SubjectEntity"]), str(row["Relation"])): canonical_objects(row) for row in base_rows}
    award = award_year_values(award_year)
    capacity = capacity_values(capacity_counter)
    output = []
    for row in read_jsonl(input_path):
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        values = base[key]
        if key[1] == "awardWonBy":
            values = union_values(values, award.get(key, []))
        elif key[1] == "hasCapacity":
            values = union_values(values, capacity.get(key, []), numeric=True)
        output.append(prediction_row(row, values))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--responses-dir", type=Path, help="Reconstruct from four archived response files")
    parser.add_argument("--input", type=Path, help="Subject/relation input; defaults to the official split file")
    parser.add_argument("--train", type=Path, help="Released-train demonstrations; defaults to the official train file")
    args = parser.parse_args()

    input_path = args.input.resolve() if args.input else ROOT / "official_release_20260808" / ("val.jsonl" if args.split == "validation" else "test.jsonl")
    train_path = args.train.resolve() if args.train else ROOT / "official_release_20260808" / "train.jsonl"
    output_dir = args.output_dir.resolve()
    pack_dir = output_dir / "packs"
    response_dir = output_dir / "responses"
    pack_dir.mkdir(parents=True, exist_ok=True)
    response_dir.mkdir(parents=True, exist_ok=True)

    base_packs = v4.export_packs(input_path, train_path, pack_dir)
    run([
        sys.executable,
        str(ROOT / "scripts" / "export_award_year_anchored_pack.py"),
        "--input", str(input_path),
        "--output", str(pack_dir / "award_year.pack.jsonl"),
        "--model", MODEL,
        "--temperature", "0.35",
        "--max-tokens", "8192",
    ])

    archived = args.responses_dir.resolve() if args.responses_dir else None
    base_responses = (
        {
            name: load_archived_response(archived, name, response_dir)
            for name in ("nonaward", "award")
        }
        if archived
        else v4.fresh_inference(base_packs, response_dir)
    )
    for name, pack in base_packs.items():
        v4.validate_response_coverage(pack, base_responses[name])
    base_rows = v4.assemble(input_path, base_responses["nonaward"], base_responses["award"])
    base_predictions = output_dir / "base_v4.predictions.jsonl"
    write_jsonl(base_predictions, base_rows)

    capacity_pack = pack_dir / "capacity_counter.pack.jsonl"
    run([
        sys.executable,
        str(ROOT / "scripts" / "export_numeric_counterfactual_pack.py"),
        "--input", str(input_path),
        "--baseline", str(base_predictions),
        "--output", str(capacity_pack),
        "--relations", "hasCapacity",
        "--model", MODEL,
        "--frames", "counter_anchor",
        "--limit", "0",
    ])
    award_year_pack = pack_dir / "award_year.pack.jsonl"
    if archived:
        award_year_response = load_archived_response(archived, "award_year", response_dir)
        capacity_response = load_archived_response(archived, "capacity_counter", response_dir)
    else:
        award_year_response = response_dir / "award_year.responses.jsonl"
        capacity_response = response_dir / "capacity_counter.responses.jsonl"
        run_component(award_year_pack, award_year_response, 0.35, 0.95, 8192, 5)
        run_component(capacity_pack, capacity_response, 0.0, 1.0, 4096, 8)
    v4.validate_response_coverage(award_year_pack, award_year_response)
    v4.validate_response_coverage(capacity_pack, capacity_response)

    predictions = output_dir / "predictions.jsonl"
    write_jsonl(predictions, assemble_v5(input_path, base_rows, award_year_response, capacity_response))
    submission = output_dir / "submission.zip"
    v4.deterministic_zip(predictions, submission)
    validation = validate_rows(predictions, input_path)
    validate_zip(submission, predictions)
    validation["zip_valid"] = True
    (output_dir / "validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")

    report: dict[str, Any] = {
        "system_id": SYSTEM_ID,
        "split": args.split,
        "model": MODEL,
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "train_sha256": sha256(train_path),
        "rows": len(read_jsonl(predictions)),
        "predictions_sha256": sha256(predictions),
        "submission_zip_sha256": sha256(submission),
        "packs": {path.stem: sha256(path) for path in sorted(pack_dir.glob("*.jsonl"))},
        "responses": {path.stem: sha256(path) for path in sorted(response_dir.glob("*.responses.jsonl"))},
        "submission_validation": validation,
    }
    if args.split == "validation":
        report["metrics"] = evaluate_matching_predictions(read_jsonl(predictions), read_jsonl(input_path))
    (output_dir / "reconstruction_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
