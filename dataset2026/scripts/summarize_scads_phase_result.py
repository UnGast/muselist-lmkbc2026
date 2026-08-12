#!/usr/bin/env python3
"""Summarize a completed or dry-run SCADS validation-queue phase.

The queue runner records endpoint and evaluator commands. This script follows
those evaluator commands, finds common policy-report JSON files, and extracts a
compact top-candidate view for the lab book.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_option(command: list[str], option: str) -> str | None:
    for index, token in enumerate(command[:-1]):
        if token == option:
            return command[index + 1]
    return None


def metric_value(row: dict[str, Any]) -> float:
    for key in ("macro_f1", "macro-f1", "delta_macro_f1", "relation_f1", "capacity_f1"):
        value = row.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return float("-inf")


def compact_candidate(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "name",
        "source",
        "relation",
        "mode",
        "min_count",
        "validation_scope",
        "changed_rows",
        "macro_f1",
        "delta_macro_f1",
        "relation_f1",
        "relation_p",
        "relation_r",
        "capacity_f1",
        "capacity_p",
        "capacity_r",
        "candidate",
        "output",
        "summary",
        "sha256",
    ]
    return {key: row[key] for key in keys if key in row}


def extract_top_rows(report: dict[str, Any], top_n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in ("candidates", "runs"):
        value = report.get(key)
        if isinstance(value, list):
            rows.extend(row for row in value if isinstance(row, dict))
    crossfit = report.get("crossfit_selection")
    if isinstance(crossfit, dict):
        rows.append({"name": "crossfit_selection", **crossfit})
    rows.sort(key=metric_value, reverse=True)
    return [compact_candidate(row) for row in rows[:top_n]]


def candidate_report_files(output_dir: Path) -> list[Path]:
    if not output_dir.exists():
        return []
    names = [
        "broader_gemma_validation_policy_report.json",
        "qwen_capacity_choice_signal_report.json",
        "component_policy_report.json",
        "verifier_signal_policy_report.json",
        "stock_validation_policy_report.json",
        "award_same_model_consensus_sweep_report.json",
    ]
    found = [output_dir / name for name in names if (output_dir / name).exists()]
    if found:
        return sorted(found)
    return sorted(
        path
        for path in output_dir.glob("*report.json")
        if path.is_file() and path.stat().st_size > 0
    )


def summarize_job(job: dict[str, Any], root: Path, top_n: int) -> dict[str, Any]:
    evaluator_dirs: list[str] = []
    endpoint_commands = []
    evaluator_commands = []
    for command in job.get("commands", []):
        tokens = command.get("command", [])
        if not isinstance(tokens, list) or len(tokens) < 2:
            continue
        script = tokens[1] if tokens[0].endswith("python") or "python" in tokens[0] else tokens[0]
        if "run_openai_prompt_pack.py" in script:
            endpoint_commands.append(command)
        else:
            evaluator_commands.append(command)
            output_dir = find_option(tokens, "--output-dir")
            if output_dir:
                evaluator_dirs.append(output_dir)

    reports = []
    for raw_dir in evaluator_dirs:
        output_dir = root / raw_dir
        for report_path in candidate_report_files(output_dir):
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            reports.append(
                {
                    "report": str(report_path.relative_to(root)),
                    "report_sha256": sha256(report_path),
                    "baseline_macro_f1": report.get("baseline_macro_f1"),
                    "top": extract_top_rows(report, top_n),
                }
            )

    return {
        "name": job.get("name"),
        "request_count": job.get("request_count"),
        "completed_responses": job.get("completed_responses"),
        "remaining_responses": job.get("remaining_responses"),
        "pack": job.get("pack"),
        "responses": job.get("responses"),
        "responses_sha256": job.get("responses_sha256"),
        "command_statuses": [command.get("status") for command in job.get("commands", [])],
        "endpoint_command_count": len(endpoint_commands),
        "evaluator_command_count": len(evaluator_commands),
        "evaluator_output_dirs": evaluator_dirs,
        "evaluator_reports": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--top-n", type=int, default=8)
    args = parser.parse_args()

    run_report = json.loads(args.run_report.read_text(encoding="utf-8"))
    jobs = [summarize_job(job, args.root, args.top_n) for job in run_report.get("jobs", [])]
    completed = sum(int(job.get("completed_responses") or 0) for job in jobs)
    remaining = sum(int(job.get("remaining_responses") or 0) for job in jobs)
    summary = {
        "goal": "summarize SCADS validation-queue phase results",
        "run_report": str(args.run_report),
        "run_report_sha256": sha256(args.run_report),
        "execute": run_report.get("execute"),
        "baseline": run_report.get("baseline"),
        "selected_phases": run_report.get("selected_phases", []),
        "job_count": len(jobs),
        "completed_responses": completed,
        "remaining_responses": remaining,
        "jobs": jobs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "job_count": len(jobs),
                "completed_responses": completed,
                "remaining_responses": remaining,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
