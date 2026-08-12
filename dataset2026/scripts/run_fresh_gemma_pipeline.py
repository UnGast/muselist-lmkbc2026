#!/usr/bin/env python3
"""Export, run, assemble, validate, and package the standalone Gemma system."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from expand_numeric_predictions import expanded_objects
from import_responses import raw_content
from lmkbc_utils import (
    NUMERIC_RELATIONS,
    aggregate_samples,
    canonical_objects,
    evaluate_matching_predictions,
    normalize_string,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)
from validate_final_candidate import validate_rows, validate_zip


ROOT = Path(__file__).resolve().parents[1]
METHOD_PATH = ROOT / "reproduction" / "gemma31b_robust_v1" / "method.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_method() -> dict:
    return json.loads(METHOD_PATH.read_text(encoding="utf-8"))


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def export_packs(
    method: dict,
    input_path: Path,
    pack_dir: Path,
    train_path: Path | None = None,
) -> None:
    train_path = train_path or ROOT / "data" / "train.jsonl"
    pack_dir.mkdir(parents=True, exist_ok=True)
    for spec in method["packs"]:
        output = pack_dir / f"{spec['id']}.pack.jsonl"
        command = [
            sys.executable,
            str(ROOT / "scripts" / "export_prompt_pack.py"),
            "--input", str(input_path),
            "--train", str(train_path),
            "--output", str(output),
            "--mode", spec["mode"],
            "--samples", str(spec["samples"]),
            "--few-shot", str(spec["few_shot"]),
            "--model", method["model"],
            "--temperature", str(spec["temperature"]),
            "--max-tokens", str(spec["max_tokens"]),
        ]
        if spec["relations"]:
            command += ["--relations", spec["relations"]]
        run(command)


def run_inference(method: dict, pack_dir: Path) -> None:
    env = os.environ.copy()
    for spec in method["packs"]:
        pack = pack_dir / f"{spec['id']}.pack.jsonl"
        output = pack_dir / f"{spec['id']}.responses.jsonl"
        if not read_jsonl(pack):
            write_jsonl(output, [])
            continue
        runner = [
            sys.executable,
            str(ROOT / "scripts" / "run_openai_prompt_pack.py"),
        ]
        options = [
            "--model", method["model"],
            "--temperature", str(spec["temperature"]),
            "--max-tokens", str(spec["max_tokens"]),
            "--timeout", "180",
            "--retries", "4",
            "--retry-sleep", "2",
            "--resume",
            "--continue-on-error",
            "--disable-fallbacks",
            "--workers", "8",
        ]
        run(runner + [str(pack), "--output", str(output)] + options, env=env)
        recover_incomplete_responses(pack, output, runner, options, env)


def response_is_complete(row: dict) -> bool:
    return not row.get("error") and bool(raw_content(row).strip())


def recover_incomplete_responses(
    pack_path: Path,
    response_path: Path,
    runner: list[str],
    options: list[str],
    env: dict[str, str],
    rounds: int = 3,
) -> None:
    """Re-query failed/blank requests and preserve canonical pack ordering."""
    requests = read_jsonl(pack_path)
    request_by_id = {row["request_id"]: row for row in requests}
    responses = {
        row.get("request_id"): row
        for row in read_jsonl(response_path)
        if row.get("request_id") in request_by_id
    }
    for round_index in range(1, rounds + 1):
        invalid_ids = [
            row["request_id"]
            for row in requests
            if not response_is_complete(responses.get(row["request_id"], {}))
        ]
        if not invalid_ids:
            break
        retry_pack = response_path.with_name(f"{response_path.stem}.retry{round_index}.pack.jsonl")
        retry_output = response_path.with_name(f"{response_path.stem}.retry{round_index}.jsonl")
        write_jsonl(retry_pack, [request_by_id[request_id] for request_id in invalid_ids])
        # A retry artifact may itself contain a prior transport error. It must
        # not participate in the runner's normal resume behavior.
        retry_output.unlink(missing_ok=True)
        run(runner + [str(retry_pack), "--output", str(retry_output)] + options, env=env)
        for row in read_jsonl(retry_output):
            if row.get("request_id") in request_by_id and response_is_complete(row):
                responses[row["request_id"]] = row
    write_jsonl(
        response_path,
        [responses[row["request_id"]] for row in requests if row["request_id"] in responses],
    )


def validate_response_coverage(method: dict, pack_dir: Path) -> dict[str, dict[str, int]]:
    """Reject incomplete or ambiguous inference before parsing any model output."""
    audit: dict[str, dict[str, int]] = {}
    for spec in method["packs"]:
        pack_path = pack_dir / f"{spec['id']}.pack.jsonl"
        response_path = pack_dir / f"{spec['id']}.responses.jsonl"
        expected = [row["request_id"] for row in read_jsonl(pack_path)]
        responses = read_jsonl(response_path)
        actual = [row.get("request_id") for row in responses]
        errors = [row for row in responses if row.get("error")]
        empty = [row for row in responses if not raw_content(row).strip()]
        duplicate_count = len(actual) - len(set(actual))
        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected), key=str)
        if len(actual) != len(expected) or duplicate_count or missing or unexpected or errors or empty:
            raise ValueError(
                f"Invalid responses for {spec['id']}: expected={len(expected)}, "
                f"actual={len(actual)}, duplicates={duplicate_count}, missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}, errors={len(errors)}, empty={len(empty)}"
            )
        audit[spec["id"]] = {
            "expected": len(expected),
            "actual": len(actual),
            "errors": 0,
            "empty_raw": 0,
            "duplicate_request_ids": 0,
        }
    return audit


def parse_responses(path: Path, min_count: int = 1) -> list[dict]:
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    for row in read_jsonl(path):
        raw = raw_content(row)
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(raw)
        if row["Relation"] in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in parsed):
            parsed = parse_numeric_candidates(raw)
        key = (int(row["row_index"]), row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
    return [
        prediction_row(
            {"SubjectEntity": subject, "Relation": relation},
            aggregate_samples(relation, samples, None, min_count),
        )
        for (_, subject, relation), samples in sorted(grouped.items())
    ]


def index(rows: list[dict]) -> dict[tuple[str, str], list[str]]:
    return {(row["SubjectEntity"], row["Relation"]): canonical_objects(row) for row in rows}


def dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = normalize_string(value) or str(value).strip()
        if key and key not in seen:
            seen.add(key)
            result.append(str(value))
    return result


AREA_STAGES = [
    (0.75, 25, 200, 0), (1.25, 1, 50, 0), (0.9, 1000, 5000, 0),
    (0.75, 25, 100, 2), (4.0, 1, 5, 2), (0.85, 10, 25, 2), (0.5, 2000, 5000, 0),
    (2.0, 0.1, 1, 0), (1.67, 100, 200, 2), (0.33, 10000, 20000, 0),
    (0.1, 1, 5, 2), (0.67, 1000, 2000, 2),
    (1.33, 13000, 14000, 0), (0.6, 8500, 10000, 0), (0.9, 300, 500, 0),
]

CAPACITY_STAGES = [
    (0.33, 15000, 15000, 0),
    (0.67, 8000, 10000, 0), (0.8, 30000, 50000, 0), (0.5, None, 2000, 0), (0.4, 5000, 5000, 0),
    (1.25, 8000, 8000, 0), (1.33, 5000, 5000, 0), (0.25, 20000, 20000, 0), (0.75, 8000, 12000, 2),
    (1.33, 20000, 20000, 0), (0.2, 10000, 10000, 0), (0.5, 10000, 10000, 0),
    (2.0, 10000, 10000, 0), (4.0, 10000, 10000, 0),
    (1.15, 25000, 25000, 0), (0.33, 3000, 3000, 0), (3.0, 4000, 4000, 0),
]


def expand(values: list[str], stages: list[tuple[float, float | None, float | None, int]]) -> list[str]:
    result = list(values)
    for factor, low, high, cap in stages:
        result = expanded_objects(result, [factor], cap, low, high)
    return result


def expand_capacity(values: list[str]) -> list[str]:
    result = expand(values, CAPACITY_STAGES)
    # The historical final stage appended a 30000 candidate to exact 6000/8000
    # source values.
    for value in list(values):
        number = parse_float(value)
        if number in {6000.0, 8000.0}:
            result = dedupe(result + ["30000"])
    return result


def assemble(input_path: Path, pack_dir: Path) -> list[dict]:
    components = {
        "definition": index(parse_responses(pack_dir / "definition.responses.jsonl")),
        "award_concise": index(parse_responses(pack_dir / "award_concise.responses.jsonl")),
        "award_canonical": index(parse_responses(pack_dir / "award_canonical.responses.jsonl")),
        "award_decompose": index(parse_responses(pack_dir / "award_decompose.responses.jsonl")),
        "stock_direct": index(parse_responses(pack_dir / "stock_direct.responses.jsonl")),
        "border_direct": index(parse_responses(pack_dir / "border_direct.responses.jsonl")),
        "area_numeric": index(parse_responses(pack_dir / "area_numeric.responses.jsonl")),
        "capacity_numeric": index(parse_responses(pack_dir / "capacity_numeric.responses.jsonl")),
        "capacity_context": index(parse_responses(pack_dir / "capacity_context_fewshot3.responses.jsonl")),
        "death_consensus": index(parse_responses(pack_dir / "death_consensus.responses.jsonl", min_count=4)),
    }
    output = []
    for source in read_jsonl(input_path):
        key = (source["SubjectEntity"], source["Relation"])
        relation = source["Relation"]
        if relation == "awardWonBy":
            values = dedupe(
                components["award_decompose"].get(key, [])
                + components["award_concise"].get(key, [])
                + components["award_canonical"].get(key, [])
            )[:90]
        elif relation == "companyTradesAtStockExchange":
            values = components["stock_direct"].get(key, []) or components["definition"].get(key, [])
        elif relation == "countryLandBordersCountry":
            values = components["border_direct"].get(key, [])
        elif relation == "hasArea":
            values = expand(components["area_numeric"].get(key, []), AREA_STAGES)
        elif relation == "hasCapacity":
            values = expand_capacity(components["capacity_numeric"].get(key, []))
            if not values:
                values = components["capacity_context"].get(key, [])
        elif relation == "personHasCityOfDeath":
            values = components["death_consensus"].get(key, [])
        else:
            raise ValueError(f"Unsupported relation: {relation}")
        output.append(prediction_row(source, values))
    return output


def deterministic_zip(predictions: Path, output: Path) -> None:
    info = zipfile.ZipInfo("predictions.jsonl", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(info, predictions.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--responses-dir", type=Path, help="Use response files from this directory instead of querying")
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    method = load_method()
    input_path = ROOT / "data" / ("val.jsonl" if args.split == "validation" else "test.jsonl")
    output_dir = args.output_dir.resolve()
    pack_dir = output_dir / "packs"
    output_dir.mkdir(parents=True, exist_ok=True)
    export_packs(method, input_path, pack_dir)

    if args.responses_dir:
        for spec in method["packs"]:
            src = args.responses_dir / f"{spec['id']}.responses.jsonl"
            dst = pack_dir / src.name
            if not src.exists():
                raise SystemExit(f"Missing archived response: {src}")
            dst.write_bytes(src.read_bytes())
    elif not args.skip_inference:
        run_inference(method, pack_dir)

    missing = [pack_dir / f"{spec['id']}.responses.jsonl" for spec in method["packs"] if not (pack_dir / f"{spec['id']}.responses.jsonl").exists()]
    if missing:
        raise SystemExit("Missing responses:\n" + "\n".join(str(path) for path in missing))

    response_audit = validate_response_coverage(method, pack_dir)

    predictions = output_dir / "predictions.jsonl"
    rows = assemble(input_path, pack_dir)
    write_jsonl(predictions, rows)
    submission_zip = output_dir / "submission.zip"
    deterministic_zip(predictions, submission_zip)
    validation_report = validate_rows(predictions, input_path)
    validate_zip(submission_zip, predictions)
    validation_report["zip_valid"] = True
    (output_dir / "validation_report.json").write_text(
        json.dumps(validation_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report = {
        "system_id": method["system_id"],
        "split": args.split,
        "input": str(input_path),
        "input_sha256": sha256(input_path),
        "rows": len(rows),
        "predictions": str(predictions),
        "predictions_sha256": sha256(predictions),
        "submission_zip_sha256": sha256(submission_zip),
        "response_audit": response_audit,
        "submission_validation": validation_report,
        "packs": {spec["id"]: {"pack_sha256": sha256(pack_dir / f"{spec['id']}.pack.jsonl"), "responses_sha256": sha256(pack_dir / f"{spec['id']}.responses.jsonl")} for spec in method["packs"]},
    }
    if args.split == "validation":
        report["metrics"] = evaluate_matching_predictions(rows, read_jsonl(input_path))
    (output_dir / "reconstruction_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
