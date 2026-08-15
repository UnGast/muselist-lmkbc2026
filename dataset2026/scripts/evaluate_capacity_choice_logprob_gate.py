#!/usr/bin/env python3
"""Cross-fit a conservative capacity replacement gate using final-token confidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_object_list, read_jsonl, write_jsonl


THRESHOLDS: tuple[float | None, ...] = (
    None,
    -1e-6,
    -1e-5,
    -1e-4,
    -1e-3,
    -1e-2,
    -1e-1,
    -0.5,
    -1.0,
    -2.0,
    -4.0,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def decision_logprob(row: dict[str, Any]) -> float | None:
    content = (row.get("logprobs") or {}).get("content") or []
    for token in content:
        text = token.get("token", "")
        # Providers may tokenize the same JSON branch as either `":["` or
        # ` ["`; the first token containing the opening string-list marker is
        # the nonempty-vs-empty decision whose probability we need.
        if '["' in text:
            value = token.get("logprob")
            return float(value) if value is not None else None
    return None


def strict_choice(row: dict[str, Any]) -> list[str]:
    allowed = {str(value) for value in row.get("candidate_values", [])}
    parsed = parse_object_list(raw_content(row))
    if parsed and str(parsed[0]) in allowed:
        return [str(parsed[0])]
    return []


def apply(rows: list[dict[str, Any]], evidence: dict[tuple[str, str], dict[str, Any]], threshold: float | None) -> tuple[list[dict[str, Any]], int]:
    out = deepcopy(rows)
    changed = 0
    if threshold is None:
        return out, changed
    for row in out:
        item = evidence.get(key(row))
        if not item or not item["choice"] or item["decision_logprob"] is None:
            continue
        if item["decision_logprob"] < threshold:
            continue
        if canonical_objects(row) != item["choice"]:
            row["ObjectEntities"] = item["choice"]
            changed += 1
    return out, changed


def score(rows: list[dict[str, Any]], gold: list[dict[str, Any]]) -> float:
    return evaluate_predictions(rows, gold)["hasCapacity"]["macro-f1"]


def threshold_sort_value(threshold: float | None) -> float:
    return math.inf if threshold is None else threshold


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    baseline = read_jsonl(args.baseline)
    responses = read_jsonl(args.responses)
    gold_all = read_jsonl(args.gold)
    gold_by_key = {key(row): row for row in gold_all}
    rows = [row for row in baseline if key(row) in gold_by_key]
    gold = [gold_by_key[key(row)] for row in rows]
    response_by_key = {key(row): row for row in responses}
    evidence = {
        row_key: {"choice": strict_choice(row), "decision_logprob": decision_logprob(row)}
        for row_key, row in response_by_key.items()
    }

    grid = []
    for threshold in THRESHOLDS:
        candidate, changed = apply(rows, evidence, threshold)
        grid.append({"threshold": threshold, "capacity_f1": score(candidate, gold), "changed_rows": changed})

    oof = deepcopy(rows)
    selected = Counter()
    fold_records = []
    for held_index, held_row in enumerate(rows):
        train_rows = [row for i, row in enumerate(rows) if i != held_index]
        train_gold = [row for i, row in enumerate(gold) if i != held_index]
        scored = []
        for threshold in THRESHOLDS:
            candidate, changed = apply(train_rows, evidence, threshold)
            scored.append((score(candidate, train_gold), threshold_sort_value(threshold), threshold, changed))
        _, _, chosen, train_changes = max(scored)
        selected[str(chosen)] += 1
        held_candidate, held_changes = apply([held_row], evidence, chosen)
        oof[held_index] = held_candidate[0]
        fold_records.append({
            "SubjectEntity": held_row["SubjectEntity"],
            "threshold": chosen,
            "train_changed_rows": train_changes,
            "held_changed": bool(held_changes),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    oof_path = args.output_dir / "oof.predictions.jsonl"
    write_jsonl(oof_path, oof)
    report = {
        "baseline": str(args.baseline),
        "responses": str(args.responses),
        "gold": str(args.gold),
        "rows": len(rows),
        "responses_with_logprobs": sum(row.get("logprobs") is not None for row in responses),
        "strict_nonempty_choices": sum(bool(item["choice"]) for item in evidence.values()),
        "nonempty_choices_with_decision_logprob": sum(bool(item["choice"]) and item["decision_logprob"] is not None for item in evidence.values()),
        "baseline_capacity_f1": score(rows, gold),
        "oof_capacity_f1": score(oof, gold),
        "oof_changed_rows": sum(canonical_objects(a) != canonical_objects(b) for a, b in zip(rows, oof, strict=True)),
        "selected_threshold_counts": dict(selected),
        "grid": grid,
        "folds": fold_records,
        "sha256": {"responses": sha256(args.responses), "oof_predictions": sha256(oof_path)},
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ["rows", "baseline_capacity_f1", "oof_capacity_f1", "oof_changed_rows", "selected_threshold_counts", "grid", "sha256"]}, indent=2))
    print(f"report_sha256={sha256(report_path)}")


if __name__ == "__main__":
    main()
