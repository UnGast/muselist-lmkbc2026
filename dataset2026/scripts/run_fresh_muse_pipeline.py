#!/usr/bin/env python3
"""Run or reconstruct the promoted Muse Glimmer LM-KBC 2026 pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    aggregate_samples,
    evaluate_matching_predictions,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)
from validate_final_candidate import validate_rows, validate_zip


ROOT = Path(__file__).resolve().parents[1]
MODEL = "meta/muse-glimmer-30b"
SYSTEM_ID = "lmkbc2026-muse-glimmer30b-august-v4-award-multiframe"
RELATIONS_SOURCE = {
    "companyTradesAtStockExchange": "direct",
    "countryLandBordersCountry": "direct",
    "hasCapacity": "direct",
}
RELATIONS_RELEVANT_DIVERSE = {
    "hasArea": "direct",
    "personHasCityOfDeath": "direct",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def relation_modes(values: dict[str, str]) -> str:
    return ",".join(f"{relation}={mode}" for relation, mode in values.items())


def export_pack(
    input_path: Path,
    train_path: Path,
    output: Path,
    modes: dict[str, str],
    strategy: str,
    samples: int,
    max_tokens: int,
) -> None:
    run([
        sys.executable,
        str(ROOT / "scripts" / "export_selected_demo_pack.py"),
        "--input", str(input_path),
        "--train", str(train_path),
        "--output", str(output),
        "--model", MODEL,
        "--relation-modes", relation_modes(modes),
        "--strategy", strategy,
        "--few-shot", "5",
        "--samples", str(samples),
        "--temperature", "0",
        "--max-tokens", str(max_tokens),
    ])


def export_packs(input_path: Path, train_path: Path, pack_dir: Path) -> dict[str, Path]:
    pack_dir.mkdir(parents=True, exist_ok=True)
    source = pack_dir / "source_direct.pack.jsonl"
    relevant = pack_dir / "relevant_diverse_direct.pack.jsonl"
    award = pack_dir / "award_long_precise_4frame.pack.jsonl"
    export_pack(input_path, train_path, source, RELATIONS_SOURCE, "source", 1, 4096)
    export_pack(input_path, train_path, relevant, RELATIONS_RELEVANT_DIVERSE, "relevant_diverse", 1, 4096)
    export_pack(input_path, train_path, award, {"awardWonBy": "award_long_precise"}, "source", 4, 8192)
    nonaward = pack_dir / "nonaward.pack.jsonl"
    write_jsonl(nonaward, read_jsonl(source) + read_jsonl(relevant))
    return {"nonaward": nonaward, "award": award}


def runner_command(pack: Path, output: Path, max_tokens: int, workers: int) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts" / "run_openai_prompt_pack.py"),
        str(pack),
        "--output", str(output),
        "--model", MODEL,
        "--temperature", "0",
        "--top-p", "1",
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


def reconcile(pack: Path, primary: Path, output: Path, env: dict[str, str], workers: int) -> None:
    retry_pack = output.with_name(f"{output.stem}.retry.pack.jsonl")
    retry_response = output.with_name(f"{output.stem}.retry.responses.jsonl")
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
        run(runner_command(retry_pack, retry_response, 8192, workers), env=env)
        command.extend(["--retry-response", str(retry_response)])
    run(command)


def fresh_inference(packs: dict[str, Path], response_dir: Path) -> dict[str, Path]:
    env = os.environ.copy()
    outputs: dict[str, Path] = {}
    for name, primary_tokens, workers in (("nonaward", 4096, 8), ("award", 8192, 6)):
        primary = response_dir / f"{name}.primary.responses.jsonl"
        complete = response_dir / f"{name}.responses.jsonl"
        run(runner_command(packs[name], primary, primary_tokens, workers), env=env)
        reconcile(packs[name], primary, complete, env, workers)
        outputs[name] = complete
    return outputs


def load_archived_responses(responses_dir: Path, output_dir: Path) -> dict[str, Path]:
    outputs = {}
    for name in ("nonaward", "award"):
        source = responses_dir / f"{name}.responses.jsonl"
        if not source.exists():
            raise SystemExit(f"Missing archived response file: {source}")
        destination = output_dir / source.name
        destination.write_bytes(source.read_bytes())
        outputs[name] = destination
    return outputs


def validate_response_coverage(pack: Path, responses: Path) -> dict[str, int]:
    expected = [str(row["request_id"]) for row in read_jsonl(pack)]
    rows = read_jsonl(responses)
    actual = [str(row.get("request_id", "")) for row in rows]
    if actual != expected:
        raise ValueError(f"Response IDs/order do not match {pack}")
    errors = sum(bool(row.get("error")) for row in rows)
    blanks = sum(not raw_content(row).strip() for row in rows)
    if errors or blanks or len(actual) != len(set(actual)):
        raise ValueError(f"Invalid responses for {pack}: errors={errors}, blanks={blanks}")
    return {"requests": len(expected), "errors": 0, "blank_final_content": 0}


def parse_responses(path: Path, min_count: int) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    for row in read_jsonl(path):
        segment = final_answer_segment(raw_content(row))
        values = parse_object_list(segment)
        if row["Relation"] in {"hasArea", "hasCapacity"} and not any(parse_float(value) is not None for value in values):
            values = parse_numeric_candidates(segment)
        grouped[(str(row["SubjectEntity"]), str(row["Relation"]))].append(values)
    return {
        key: aggregate_samples(key[1], samples, None, min_count)
        for key, samples in grouped.items()
    }


def assemble(input_path: Path, nonaward: Path, award: Path) -> list[dict[str, Any]]:
    values = parse_responses(nonaward, 1)
    values.update(parse_responses(award, 2))
    return [
        prediction_row(row, values.get((str(row["SubjectEntity"]), str(row["Relation"])), []))
        for row in read_jsonl(input_path)
    ]


def deterministic_zip(predictions: Path, output: Path) -> None:
    info = zipfile.ZipInfo("predictions.jsonl", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr(info, predictions.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--responses-dir", type=Path, help="Reconstruct from archived canonical responses")
    parser.add_argument("--input", type=Path, help="Subject/relation input; defaults to the official split file")
    parser.add_argument("--train", type=Path, help="Released-train demonstrations; defaults to the official train file")
    args = parser.parse_args()

    input_path = args.input.resolve() if args.input else ROOT / "official_release_20260808" / ("val.jsonl" if args.split == "validation" else "test.jsonl")
    train_path = args.train.resolve() if args.train else ROOT / "official_release_20260808" / "train.jsonl"
    output_dir = args.output_dir.resolve()
    pack_dir = output_dir / "packs"
    response_dir = output_dir / "responses"
    output_dir.mkdir(parents=True, exist_ok=True)
    response_dir.mkdir(parents=True, exist_ok=True)
    packs = export_packs(input_path, train_path, pack_dir)
    responses = (
        load_archived_responses(args.responses_dir.resolve(), response_dir)
        if args.responses_dir
        else fresh_inference(packs, response_dir)
    )
    response_audit = {name: validate_response_coverage(packs[name], responses[name]) for name in packs}

    predictions = output_dir / "predictions.jsonl"
    write_jsonl(predictions, assemble(input_path, responses["nonaward"], responses["award"]))
    submission_zip = output_dir / "submission.zip"
    deterministic_zip(predictions, submission_zip)
    validation = validate_rows(predictions, input_path)
    validate_zip(submission_zip, predictions)
    validation["zip_valid"] = True
    (output_dir / "validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")

    report: dict[str, Any] = {
        "system_id": SYSTEM_ID,
        "split": args.split,
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "train_sha256": sha256(train_path),
        "model": MODEL,
        "rows": len(read_jsonl(predictions)),
        "predictions_sha256": sha256(predictions),
        "submission_zip_sha256": sha256(submission_zip),
        "response_audit": response_audit,
        "packs": {name: {"path": str(path), "sha256": sha256(path)} for name, path in packs.items()},
        "responses": {name: {"path": str(path), "sha256": sha256(path)} for name, path in responses.items()},
        "submission_validation": validation,
    }
    if args.split == "validation":
        report["metrics"] = evaluate_matching_predictions(read_jsonl(predictions), read_jsonl(input_path))
    (output_dir / "reconstruction_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
