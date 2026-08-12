#!/usr/bin/env python3
"""Execute the complete submitted MuseList pipeline with new model calls.

This is the procedural-replication companion to ``reproduce_full_v15.sh``.
It regenerates every dependent prompt pack from the newly produced parent
predictions.  Consequently, no archived downstream model output enters a
fresh run.  ``--mode archived-smoke`` is provided only to verify this driver's
pack generation, parsing, and transformation logic without paid API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "dataset2026"
SCRIPTS = DATA / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

import run_fresh_muse_pipeline as base_runner  # noqa: E402
from import_responses import raw_content  # noqa: E402
from lmkbc_utils import evaluate_predictions, read_jsonl, write_jsonl  # noqa: E402
from reconstruct_v15_from_archives import (  # noqa: E402
    apply_minimal_consensus,
    apply_residual,
    apply_stock,
    apply_v15,
)
from validate_final_candidate import validate_rows, validate_zip  # noqa: E402


PINNED_CONFIG_PATH = HERE / "fresh_v15_config.json"
PINNED_CONFIG = json.loads(PINNED_CONFIG_PATH.read_text())
MODEL = str(PINNED_CONFIG["model"])
SYSTEM_ID = "lmkbc2026-muse-glimmer30b-v15-fresh-procedural-replication"
OFFICIAL = DATA / "official_release_20260808"
ARCHIVED_V8 = DATA / "reproduction/muse_glimmer30b_august_v8/archived"
ARCHIVED_LATER = {
    "validation": {
        "stock": DATA / "runs/api_smoke/openrouter_muse_stock_ticker_prefix_validation_transfer_20260811/ticker_prefix.merged.responses.jsonl",
        "residual_1": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_residual_validation_20260812/residual.responses.jsonl",
        "residual_2": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_residual_round2_validation_20260812/residual.responses.jsonl",
        "syntax": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_minimal_validation_20260812/prefill.responses.jsonl",
        "list_identity": DATA / "runs/api_smoke/openrouter_muse_award_wikipedia_list_validation_20260812/slugs.responses.jsonl",
        "list_table": DATA / "runs/api_smoke/openrouter_muse_award_wikipedia_list_validation_20260812/ledger.responses.jsonl",
    },
    "test": {
        "stock": DATA / "runs/api_smoke/openrouter_muse_stock_ticker_prefix_test_20260811/ticker_prefix.merged.responses.jsonl",
        "residual_1": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_residual_test_20260812/residual.responses.jsonl",
        "residual_2": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_residual_round2_test_20260812/residual.responses.jsonl",
        "syntax": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_minimal_test_20260812/prefill.responses.jsonl",
        "list_identity": DATA / "runs/api_smoke/openrouter_muse_award_wikipedia_list_test_20260812/slugs.responses.jsonl",
        "list_table": DATA / "runs/api_smoke/openrouter_muse_award_wikipedia_list_test_20260812/ledger.responses.jsonl",
    },
}


STAGE_SETTINGS: dict[str, dict[str, Any]] = PINNED_CONFIG["stage_settings"]
RETRY_POLICY: dict[str, Any] = PINNED_CONFIG["retry_policy"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=DATA, env=env, check=True)


def runner_command(pack: Path, output: Path, settings: dict[str, Any], resume: bool = False) -> list[str]:
    command = [
        sys.executable,
        str(SCRIPTS / "run_openai_prompt_pack.py"),
        str(pack),
        "--output", str(output),
        "--model", MODEL,
        "--temperature", str(settings["temperature"]),
        "--max-tokens", str(settings["max_tokens"]),
        "--timeout", str(RETRY_POLICY["timeout_sec"]),
        "--retries", str(RETRY_POLICY["retries"]),
        "--retry-sleep", str(RETRY_POLICY["retry_sleep_sec"]),
        "--workers", str(settings["workers"]),
        "--continue-on-error",
        "--no-provider-fallbacks",
    ]
    if settings["top_p"] is not None:
        command.extend(["--top-p", str(settings["top_p"])])
    if settings["reasoning_effort"] is not None:
        command.extend(["--reasoning-effort", str(settings["reasoning_effort"])])
    if resume:
        command.append("--resume")
    return command


def run_component(pack: Path, output: Path, settings: dict[str, Any], resume: bool) -> None:
    """Run a complete pack, retry unresolved rows once, and preserve pack order."""
    env = os.environ.copy()
    primary = output.with_name(f"{output.stem}.primary.jsonl")
    pack_identity = output.with_name(f"{output.stem}.pack.sha256")
    current_pack_hash = sha256(pack)
    if resume and pack_identity.exists() and pack_identity.read_text().strip() != current_pack_hash:
        raise RuntimeError(f"Refusing to resume against a changed prompt pack: {pack}")
    pack_identity.write_text(current_pack_hash + "\n")
    retry_pack = output.with_name(f"{output.stem}.retry.pack.jsonl")
    retry_response = output.with_name(f"{output.stem}.retry.responses.jsonl")
    run(runner_command(pack, primary, settings, resume=resume), env)
    run([
        sys.executable, str(SCRIPTS / "reconcile_prompt_responses.py"),
        "--pack", str(pack), "--primary", str(primary),
        "--retry-pack-output", str(retry_pack),
    ])
    retry_rows = read_jsonl(retry_pack)
    merge = [
        sys.executable, str(SCRIPTS / "reconcile_prompt_responses.py"),
        "--pack", str(pack), "--primary", str(primary),
        "--retry-pack-output", str(output.with_name(f"{output.stem}.retry_remaining.pack.jsonl")),
        "--merged-output", str(output), "--fill-missing-empty",
    ]
    if retry_rows:
        run(runner_command(retry_pack, retry_response, settings, resume=resume), env)
        merge.extend(["--retry-response", str(retry_response)])
    run(merge)


def audit_response(pack: Path, response: Path) -> dict[str, Any]:
    expected = [str(row["request_id"]) for row in read_jsonl(pack)]
    rows = read_jsonl(response)
    actual = [str(row.get("request_id", "")) for row in rows]
    if actual != expected:
        raise RuntimeError(f"Response IDs/order do not match pack: {response}")
    usage_totals: dict[str, float] = {}
    providers: set[str] = set()
    response_models: set[str] = set()
    for row in rows:
        metadata = row.get("provider_metadata") or {}
        if metadata.get("provider"):
            providers.add(str(metadata["provider"]))
        if metadata.get("response_model"):
            response_models.add(str(metadata["response_model"]))
        for key, value in (metadata.get("usage") or {}).items():
            if isinstance(value, (int, float)):
                usage_totals[key] = usage_totals.get(key, 0.0) + float(value)
    return {
        "planned_requests": len(expected),
        "response_rows": len(rows),
        "api_attempts": sum(int(row.get("attempts", 1)) for row in rows),
        "errors": sum(bool(row.get("error")) for row in rows),
        "blank_outputs": sum(not raw_content(row).strip() for row in rows),
        "elapsed_sec_sum": round(sum(float(row.get("elapsed_sec", 0.0)) for row in rows), 3),
        "provider_usage_totals": usage_totals,
        "providers": sorted(providers),
        "returned_models": sorted(response_models),
        "pack_sha256": sha256(pack),
        "responses_sha256": sha256(response),
    }


def obtain_response(
    *, mode: str, split: str, stage: str, pack: Path, output: Path, settings: dict[str, Any], resume: bool
) -> dict[str, Any]:
    if mode == "archived-smoke":
        source = ARCHIVED_LATER[split][stage]
        output.parent.mkdir(parents=True, exist_ok=True)
        archived_rows = read_jsonl(source)
        pack_rows = read_jsonl(pack)
        if len(archived_rows) != len(pack_rows):
            raise RuntimeError(f"Archived response coverage differs from regenerated pack: {stage}")
        aligned = []
        for archived, request in zip(archived_rows, pack_rows, strict=True):
            archived_key = str(archived.get("SubjectEntity")), str(archived.get("Relation"))
            request_key = str(request.get("SubjectEntity")), str(request.get("Relation"))
            if archived_key != request_key:
                raise RuntimeError(f"Archived response order differs from regenerated pack: {stage}")
            if archived.get("prompt_sha256") != request.get("prompt_sha256"):
                raise RuntimeError(f"Archived response prompt differs from regenerated pack: {stage} / {request_key}")
            aligned.append({**archived, "request_id": request["request_id"]})
        write_jsonl(output, aligned)
    else:
        if resume and output.exists():
            pack_identity = output.with_name(f"{output.stem}.pack.sha256")
            if not pack_identity.exists() or pack_identity.read_text().strip() != sha256(pack):
                raise RuntimeError(f"Refusing merged-response resume against an unverified or changed pack: {pack}")
        else:
            run_component(pack, output, settings, resume)
    result = audit_response(pack, output)
    result["settings"] = settings
    result["response_source"] = mode
    return result


def export(command: list[str]) -> None:
    run([sys.executable, *command])


def write_stage(rows: list[dict[str, Any]], path: Path) -> None:
    write_jsonl(path, rows)
    if len(rows) != 475:
        raise RuntimeError(f"Expected 475 rows, found {len(rows)} in {path}")


def tool_identity(path: Path) -> dict[str, str]:
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}


def toolchain_identities() -> dict[str, dict[str, str]]:
    paths = {
        "base_v4": SCRIPTS / "run_fresh_muse_pipeline.py",
        "base_v5": SCRIPTS / "run_fresh_muse_v5_pipeline.py",
        "base_v6": SCRIPTS / "run_fresh_muse_v6_pipeline.py",
        "base_v7": SCRIPTS / "run_fresh_muse_v7_pipeline.py",
        "base_v8": SCRIPTS / "run_fresh_muse_v8_pipeline.py",
        "api_runner": SCRIPTS / "run_openai_prompt_pack.py",
        "reconciler": SCRIPTS / "reconcile_prompt_responses.py",
        "stock_exporter": SCRIPTS / "export_stock_listing_code_pack.py",
        "residual_exporter": SCRIPTS / "export_muse_assistant_prefill_award_residual_pack.py",
        "syntax_exporter": SCRIPTS / "export_muse_assistant_prefill_award_pack.py",
        "list_exporter": SCRIPTS / "export_muse_award_wikipedia_list_route.py",
        "award_parser": SCRIPTS / "evaluate_muse_assistant_prefill_award.py",
        "list_policy": SCRIPTS / "apply_award_wikipedia_list_article_policy.py",
        "lineage_transform": HERE / "reconstruct_v15_from_archives.py",
        "evaluator": DATA / "evaluate.py",
        "validator": SCRIPTS / "validate_final_candidate.py",
        "dependency_lock": HERE / "requirements-replay.txt",
    }
    return {name: tool_identity(path) for name, path in paths.items()}


def assert_toolchain(frozen: dict[str, dict[str, str]]) -> None:
    current = toolchain_identities()
    if current != frozen:
        raise RuntimeError("Executable toolchain changed after configuration freeze")


def subject_projection(source: Path, output: Path) -> None:
    """Write the only split data made available before final evaluation."""
    rows = [
        {
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
            "ObjectEntities": [],
        }
        for row in read_jsonl(source)
    ]
    write_jsonl(output, rows)


def audit_target_exclusion(base_dir: Path) -> dict[str, Any]:
    sidecars = sorted(base_dir.rglob("*.pack.selections.jsonl"))
    checked = 0
    violations = []
    for sidecar in sidecars:
        for row in read_jsonl(sidecar):
            target = str(row["SubjectEntity"])
            checked += 1
            for demo in row.get("demonstrations", []):
                if str(demo.get("SubjectEntity", "")) == target:
                    violations.append({"sidecar": str(sidecar), "target": target})
    if violations:
        raise RuntimeError(f"Target demonstration exclusion failed: {violations[:3]}")
    return {"sidecars": len(sidecars), "target_rows_checked": checked, "violations": 0}


def execution_plan(split: str, mode: str) -> dict[str, Any]:
    return {
        "contract": "fresh-call procedural replication" if mode == "fresh" else "archived-response driver smoke test",
        "exact_bytes_expected": mode == "archived-smoke",
        "model": MODEL,
        "split": split,
        "input": str(OFFICIAL / ("val.jsonl" if split == "validation" else "test.jsonl")),
        "train": str(OFFICIAL / "train.jsonl"),
        "provider_fallbacks_disabled": True,
        "endpoint": os.environ.get("LMKBC_API_BASE", "") if mode == "fresh" else None,
        "stages": {
            "base": "run_fresh_muse_v8_pipeline.py (its frozen component settings)",
            **{
                name: settings
                for name, settings in STAGE_SETTINGS.items()
                if name not in {"list_identity_validation", "list_identity_test"}
            },
            "list_identity": STAGE_SETTINGS[f"list_identity_{split}"],
        },
        "dependency_rule": "Every downstream pack is generated from predictions produced earlier in this same run.",
        "label_rule": "Released-train labels enter only frozen demonstrations/policy provenance; validation/test objects never enter target prompts.",
    }


def run_split(split: str, output_dir: Path, mode: str, config_path: Path, config_sha256: str, resume: bool) -> dict[str, Any]:
    started = time.time()
    split_dir = output_dir / split
    packs = split_dir / "packs"
    responses = split_dir / "responses"
    stages = split_dir / "stages"
    for directory in (packs, responses, stages):
        directory.mkdir(parents=True, exist_ok=True)
    plan = execution_plan(split, mode)
    (split_dir / "execution_plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    gold_path = OFFICIAL / ("val.jsonl" if split == "validation" else "test.jsonl")
    input_path = split_dir / "subjects_only.jsonl"
    subject_projection(gold_path, input_path)
    base_dir = split_dir / "base"
    base_path = base_dir / "predictions.jsonl"
    base_config_identity = base_dir / "frozen_config.sha256"
    base_command = [
        sys.executable, str(SCRIPTS / "run_fresh_muse_v8_pipeline.py"),
        "--split", split, "--output-dir", str(base_dir),
        "--input", str(input_path), "--train", str(OFFICIAL / "train.jsonl"),
    ]
    if mode == "archived-smoke":
        base_command.extend(["--responses-dir", str(ARCHIVED_V8 / split / "responses")])
    if resume and base_path.exists():
        if not base_config_identity.exists() or base_config_identity.read_text().strip() != config_sha256:
            raise RuntimeError("Refusing base-stage resume: frozen configuration hash differs or is missing")
    else:
        run(base_command)
        base_config_identity.write_text(config_sha256 + "\n")
    base = read_jsonl(base_path)

    accounting: dict[str, Any] = {
        "base": {
            "parent_predictions_sha256": None,
            "predictions_sha256": sha256(base_path),
            "report": str(base_dir / "reconstruction_report.json"),
            "response_source": mode,
            "runner": tool_identity(SCRIPTS / "run_fresh_muse_v8_pipeline.py"),
            "target_exclusion": audit_target_exclusion(base_dir),
        }
    }

    stock_pack = packs / "stock.pack.jsonl"
    export([str(SCRIPTS / "export_stock_listing_code_pack.py"), "--input", str(input_path), "--output", str(stock_pack), "--limit", "0", "--routes", "ticker_prefix", "--model", MODEL])
    stock_response = responses / "stock.responses.jsonl"
    accounting["stock"] = obtain_response(mode=mode, split=split, stage="stock", pack=stock_pack, output=stock_response, settings=STAGE_SETTINGS["stock"], resume=resume)
    stock_rows = apply_stock(base, stock_response)
    stock_path = stages / "stock_replacement.jsonl"
    write_stage(stock_rows, stock_path)
    accounting["stock"].update({
        "parent_predictions_sha256": sha256(base_path),
        "output_predictions_sha256": sha256(stock_path),
        "exporter": tool_identity(SCRIPTS / "export_stock_listing_code_pack.py"),
        "parser": tool_identity(HERE / "reconstruct_v15_from_archives.py"),
    })

    residual_1_pack = packs / "residual_1.pack.jsonl"
    export([str(SCRIPTS / "export_muse_assistant_prefill_award_residual_pack.py"), "--input", str(input_path), "--base", str(stock_path), "--output", str(residual_1_pack), "--limit", "0", "--model", MODEL])
    residual_1_response = responses / "residual_1.responses.jsonl"
    accounting["residual_1"] = obtain_response(mode=mode, split=split, stage="residual_1", pack=residual_1_pack, output=residual_1_response, settings=STAGE_SETTINGS["residual_1"], resume=resume)
    residual_1_rows = apply_residual(stock_rows, residual_1_response)
    residual_1_path = stages / "residual_pass_1.jsonl"
    write_stage(residual_1_rows, residual_1_path)
    accounting["residual_1"].update({
        "parent_predictions_sha256": sha256(stock_path),
        "output_predictions_sha256": sha256(residual_1_path),
        "exporter": tool_identity(SCRIPTS / "export_muse_assistant_prefill_award_residual_pack.py"),
        "parser": tool_identity(SCRIPTS / "evaluate_muse_assistant_prefill_award.py"),
    })

    residual_2_pack = packs / "residual_2.pack.jsonl"
    export([str(SCRIPTS / "export_muse_assistant_prefill_award_residual_pack.py"), "--input", str(input_path), "--base", str(residual_1_path), "--output", str(residual_2_pack), "--limit", "0", "--model", MODEL])
    residual_2_response = responses / "residual_2.responses.jsonl"
    accounting["residual_2"] = obtain_response(mode=mode, split=split, stage="residual_2", pack=residual_2_pack, output=residual_2_response, settings=STAGE_SETTINGS["residual_2"], resume=resume)
    residual_2_rows = apply_residual(residual_1_rows, residual_2_response)
    residual_2_path = stages / "residual_pass_2.jsonl"
    write_stage(residual_2_rows, residual_2_path)
    accounting["residual_2"].update({
        "parent_predictions_sha256": sha256(residual_1_path),
        "output_predictions_sha256": sha256(residual_2_path),
        "exporter": tool_identity(SCRIPTS / "export_muse_assistant_prefill_award_residual_pack.py"),
        "parser": tool_identity(SCRIPTS / "evaluate_muse_assistant_prefill_award.py"),
    })

    syntax_pack = packs / "syntax.pack.jsonl"
    export([str(SCRIPTS / "export_muse_assistant_prefill_award_pack.py"), "--input", str(input_path), "--output", str(syntax_pack), "--limit", "0", "--samples", "1", "--temperature", "0", "--model", MODEL])
    syntax_response = responses / "syntax.responses.jsonl"
    accounting["syntax"] = obtain_response(mode=mode, split=split, stage="syntax", pack=syntax_pack, output=syntax_response, settings=STAGE_SETTINGS["syntax"], resume=resume)
    syntax_rows = apply_minimal_consensus(
        residual_2_rows,
        syntax_response,
        min_support=int(PINNED_CONFIG["policy"]["syntax_support"]),
    )
    syntax_path = stages / "syntax_consensus.jsonl"
    write_stage(syntax_rows, syntax_path)
    accounting["syntax"].update({
        "parent_predictions_sha256": sha256(residual_2_path),
        "output_predictions_sha256": sha256(syntax_path),
        "exporter": tool_identity(SCRIPTS / "export_muse_assistant_prefill_award_pack.py"),
        "parser": tool_identity(SCRIPTS / "evaluate_muse_assistant_prefill_award.py"),
    })

    identity_pack = packs / "list_identity.pack.jsonl"
    export([str(SCRIPTS / "export_muse_award_wikipedia_list_route.py"), "--input", str(input_path), "--output", str(identity_pack), "--limit", "0"])
    identity_response = responses / "list_identity.responses.jsonl"
    accounting["list_identity"] = obtain_response(mode=mode, split=split, stage="list_identity", pack=identity_pack, output=identity_response, settings=STAGE_SETTINGS[f"list_identity_{split}"], resume=resume)
    accounting["list_identity"].update({
        "parent_predictions_sha256": None,
        "exporter": tool_identity(SCRIPTS / "export_muse_award_wikipedia_list_route.py"),
        "parser": tool_identity(SCRIPTS / "apply_award_wikipedia_list_article_policy.py"),
    })

    table_pack = packs / "list_table.pack.jsonl"
    table_export = [str(SCRIPTS / "export_muse_award_wikipedia_list_route.py"), "--slug-responses", str(identity_response), "--output", str(table_pack), "--limit", "0", "--samples", "1", "--temperature", "0"]
    if PINNED_CONFIG["list_table_prompt_variant"][split] == "scored_original":
        table_export.append("--scored-original")
    export(table_export)
    table_response = responses / "list_table.responses.jsonl"
    accounting["list_table"] = obtain_response(mode=mode, split=split, stage="list_table", pack=table_pack, output=table_response, settings=STAGE_SETTINGS["list_table"], resume=resume)
    final_rows = apply_v15(
        syntax_rows,
        identity_response,
        table_response,
        slug_prefix=str(PINNED_CONFIG["policy"]["list_slug_prefix"]),
        min_unique_recipients=int(PINNED_CONFIG["policy"]["list_min_unique_recipients"]),
    )
    predictions = split_dir / "predictions.jsonl"
    write_stage(final_rows, predictions)
    accounting["list_table"].update({
        "parent_response_sha256": sha256(identity_response),
        "parent_predictions_sha256": sha256(syntax_path),
        "output_predictions_sha256": sha256(predictions),
        "exporter": tool_identity(SCRIPTS / "export_muse_award_wikipedia_list_route.py"),
        "parser": tool_identity(HERE / "reconstruct_v15_from_archives.py"),
    })
    submission = split_dir / "submission.zip"
    base_runner.deterministic_zip(predictions, submission)
    validation = validate_rows(predictions, input_path)
    validate_zip(submission, predictions)
    validation["zip_valid"] = True

    report: dict[str, Any] = {
        "system_id": SYSTEM_ID,
        "contract": plan["contract"],
        "frozen_config": str(config_path),
        "frozen_config_sha256": config_sha256,
        "split": split,
        "model": MODEL,
        "subjects_only_input_sha256": sha256(input_path),
        "official_split_sha256": sha256(gold_path),
        "train_sha256": sha256(OFFICIAL / "train.jsonl"),
        "predictions_sha256": sha256(predictions),
        "submission_zip_sha256": sha256(submission),
        "submission_validation": validation,
        "accounting": accounting,
        "total_planned_later_stage_requests": sum(int(value.get("planned_requests", 0)) for value in accounting.values()),
        "total_later_stage_api_attempts": sum(int(value.get("api_attempts", 0)) for value in accounting.values()),
        "wall_clock_sec": round(time.time() - started, 3),
    }
    if split == "validation":
        report["validation_scores"] = evaluate_predictions(final_rows, read_jsonl(gold_path))
    (split_dir / "fresh_run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test", "both"], default="both")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["fresh", "archived-smoke"], default="fresh")
    parser.add_argument("--confirm-model-calls", action="store_true", help="Required in fresh mode because the run sends challenge subjects to a paid external endpoint.")
    parser.add_argument("--resume", action="store_true", help="Resume already saved primary responses; refuses changed pack hashes.")
    args = parser.parse_args()
    if args.mode == "fresh" and not args.confirm_model_calls:
        raise SystemExit("Fresh mode requires --confirm-model-calls. It performs paid external model calls.")
    if args.mode == "fresh" and not os.environ.get("LMKBC_API_BASE"):
        raise SystemExit("Set LMKBC_API_BASE (for example https://openrouter.ai/api/v1).")
    if args.mode == "fresh" and not os.environ.get("LMKBC_API_KEY"):
        raise SystemExit("Set LMKBC_API_KEY for the chosen endpoint.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cost_notice = {
        "historical_logical_call_reference": {"validation": 1017, "test": 1011, "both": 2028},
        "note": "Retries can increase API attempts. Exact token usage and cost are known only after provider responses.",
        "credentials_recorded": False,
    }
    (output_dir / "cost_notice.json").write_text(json.dumps(cost_notice, indent=2) + "\n")
    frozen_config = {
        "system_id": SYSTEM_ID,
        "mode": args.mode,
        "model": MODEL,
        "endpoint": os.environ.get("LMKBC_API_BASE", "") if args.mode == "fresh" else None,
        "provider_fallbacks_disabled": PINNED_CONFIG["provider_fallbacks_disabled"],
        "retry_policy": RETRY_POLICY,
        "stage_settings": STAGE_SETTINGS,
        "train_sha256": sha256(OFFICIAL / "train.jsonl"),
        "validation_sha256": sha256(OFFICIAL / "val.jsonl"),
        "test_sha256": sha256(OFFICIAL / "test.jsonl"),
        "driver": tool_identity(Path(__file__).resolve()),
        "python": {"version": sys.version, "executable": sys.executable},
        "toolchain": toolchain_identities(),
        "pinned_config_template": tool_identity(PINNED_CONFIG_PATH),
        "policy": PINNED_CONFIG["policy"],
    }
    config_path = output_dir / "frozen_config.json"
    config_path.write_text(json.dumps(frozen_config, indent=2, sort_keys=True) + "\n")
    config_sha256 = sha256(config_path)
    splits = ["validation", "test"] if args.split == "both" else [args.split]
    reports = {}
    for split in splits:
        if sha256(config_path) != config_sha256:
            raise RuntimeError("Frozen configuration changed between split executions")
        assert_toolchain(frozen_config["toolchain"])
        reports[split] = run_split(split, output_dir, args.mode, config_path, config_sha256, args.resume)
    summary = {
        "system_id": SYSTEM_ID,
        "mode": args.mode,
        "model": MODEL,
        "splits": reports,
    }
    (output_dir / "fresh_run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
