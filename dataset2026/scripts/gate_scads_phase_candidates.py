#!/usr/bin/env python3
"""Gate SCADS phase candidates before promotion or hidden/test packaging."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, read_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def objects(row: dict[str, Any]) -> list[str]:
    return [str(value) for value in row.get("ObjectEntities", [])]


def stable_fold(row: dict[str, Any], folds: int) -> int:
    text = f"{row['Relation']}::{row['SubjectEntity']}"
    digest = hashlib.sha256(text.encode()).hexdigest()
    return int(digest[:8], 16) % folds


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def score(pred_rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = evaluate_matching_predictions(pred_rows, gold_rows)
    return {
        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
        "relations": {
            relation: {
                "f1": values["macro-f1"],
                "p": values["macro-p"],
                "r": values["macro-r"],
            }
            for relation, values in summary.items()
            if relation != "*** All Relations ***"
        },
    }


def bootstrap_delta(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    gold_rows: list[dict[str, Any]],
    bootstraps: int,
    seed: int,
) -> dict[str, float]:
    gold_by_key = {row_key(row): row for row in gold_rows}
    base_by_key = {row_key(row): row for row in baseline_rows}
    cand_by_key = {row_key(row): row for row in candidate_rows}
    keys = sorted(set(gold_by_key) & set(base_by_key) & set(cand_by_key))
    rng = random.Random(seed)
    deltas = []
    for _ in range(bootstraps):
        sample_keys = [rng.choice(keys) for _ in keys]
        base_sample = [base_by_key[key] for key in sample_keys]
        cand_sample = [cand_by_key[key] for key in sample_keys]
        gold_sample = [gold_by_key[key] for key in sample_keys]
        deltas.append(score(cand_sample, gold_sample)["macro_f1"] - score(base_sample, gold_sample)["macro_f1"])
    return {
        "delta_mean": sum(deltas) / len(deltas) if deltas else 0.0,
        "delta_p05": percentile(deltas, 0.05),
        "delta_p50": percentile(deltas, 0.50),
        "delta_p95": percentile(deltas, 0.95),
        "positive_rate": sum(1 for value in deltas if value > 0) / len(deltas) if deltas else 0.0,
    }


def fold_scores(rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]], folds: int) -> list[float]:
    gold_by_key = {row_key(row): row for row in gold_rows}
    pred_by_key = {row_key(row): row for row in rows}
    out = []
    for fold in range(folds):
        keys = [
            key
            for key in sorted(set(gold_by_key) & set(pred_by_key))
            if stable_fold(gold_by_key[key], folds) == fold
        ]
        out.append(score([pred_by_key[key] for key in keys], [gold_by_key[key] for key in keys])["macro_f1"])
    return out


def candidate_path(row: dict[str, Any]) -> str:
    for key in ("candidate", "output"):
        value = row.get(key)
        if isinstance(value, str) and value.endswith(".jsonl"):
            return value
    return ""


def iter_candidates(phase_summary: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for job in phase_summary.get("jobs", []):
        for report in job.get("evaluator_reports", []):
            for row in report.get("top", []):
                path = candidate_path(row)
                if not path:
                    continue
                out.append(
                    {
                        **row,
                        "job": job.get("name"),
                        "evaluator_report": report.get("report"),
                        "candidate_path": path,
                    }
                )
    return out


def safe_stem(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)[:160]


def changed_rows(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> list[dict[str, str]]:
    base_by_key = {row_key(row): row for row in baseline_rows}
    cand_by_key = {row_key(row): row for row in candidate_rows}
    rows = []
    for key in sorted(set(base_by_key) | set(cand_by_key)):
        base = base_by_key.get(key)
        cand = cand_by_key.get(key)
        old = objects(base) if base else []
        new = objects(cand) if cand else []
        if old == new:
            continue
        rows.append(
            {
                "SubjectEntity": key[0],
                "Relation": key[1],
                "old": "|".join(old),
                "new": "|".join(new),
                "added": "|".join(value for value in new if value not in old),
                "removed": "|".join(value for value in old if value not in new),
            }
        )
    return rows


def write_changes(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["SubjectEntity", "Relation", "old", "new", "added", "removed"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase_summary", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--changes-dir", type=Path)
    parser.add_argument("--bootstraps", type=int, default=500)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--min-positive-rate", type=float, default=0.80)
    args = parser.parse_args()

    phase_summary = json.loads(args.phase_summary.read_text(encoding="utf-8"))
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    baseline_score = score(baseline_rows, gold_rows)
    baseline_folds = fold_scores(baseline_rows, gold_rows, args.folds)
    changes_dir = args.changes_dir or args.output.with_suffix("").parent / f"{args.output.with_suffix('').name}_changes"

    gated = []
    for candidate_index, candidate in enumerate(iter_candidates(phase_summary), start=1):
        path = Path(candidate["candidate_path"])
        full_path = path if path.is_absolute() else args.root / path
        if not full_path.exists():
            gated.append({**candidate, "gate": "missing_candidate_file"})
            continue
        rows = read_jsonl(full_path)
        changes = changed_rows(baseline_rows, rows)
        changes_path = changes_dir / f"{candidate_index:03d}_{safe_stem(candidate.get('name') or full_path.stem)}.changes.tsv"
        write_changes(changes_path, changes)
        cand_score = score(rows, gold_rows)
        delta = cand_score["macro_f1"] - baseline_score["macro_f1"]
        validation_scope = str(candidate.get("validation_scope", ""))
        hard_diagnostic = "hard" in validation_scope or "zero-f1" in validation_scope.lower()
        boot = bootstrap_delta(baseline_rows, rows, gold_rows, args.bootstraps, args.seed)
        folds = fold_scores(rows, gold_rows, args.folds)
        promotable = (
            delta > 0
            and boot["delta_p05"] >= 0
            and boot["positive_rate"] >= args.min_positive_rate
            and not hard_diagnostic
        )
        gated.append(
            {
                **candidate,
                "candidate_sha256": sha256(full_path),
                "changes": str(changes_path),
                "changes_sha256": sha256(changes_path),
                "changed_rows": len(changes),
                "macro_f1": cand_score["macro_f1"],
                "delta_macro_f1": delta,
                "relations": cand_score["relations"],
                "fold_scores": folds,
                "fold_delta_min": min(c - b for c, b in zip(folds, baseline_folds)),
                "bootstrap": boot,
                "hard_diagnostic_scope": hard_diagnostic,
                "gate": "promotable_validation_candidate" if promotable else "do_not_promote_without_more_evidence",
            }
        )

    report = {
        "goal": "gate SCADS phase candidates before promotion",
        "phase_summary": str(args.phase_summary),
        "phase_summary_sha256": sha256(args.phase_summary),
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "baseline_macro_f1": baseline_score["macro_f1"],
        "baseline_relations": baseline_score["relations"],
        "changes_dir": str(changes_dir),
        "bootstraps": args.bootstraps,
        "folds": args.folds,
        "candidate_count": len(gated),
        "promotable_count": sum(1 for row in gated if row.get("gate") == "promotable_validation_candidate"),
        "candidates": sorted(gated, key=lambda row: row.get("macro_f1", 0), reverse=True),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256(args.output),
                "candidate_count": report["candidate_count"],
                "promotable_count": report["promotable_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
