#!/usr/bin/env python3
"""Train-gated saved-response consensus transfer.

This script chooses a consensus support threshold from released-train response
files, then applies the fixed threshold to a validation baseline. It is meant as
an overfit guard for saved-response consensus probes whose best threshold was
first observed on validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    NUMERIC_RELATIONS,
    aggregate_samples,
    canonical_objects,
    evaluate_matching_predictions,
    evaluate_predictions,
    normalize_string,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


RELATION_COUNTS = {
    "awardWonBy": 10,
    "companyTradesAtStockExchange": 100,
    "countryLandBordersCountry": 68,
    "hasArea": 100,
    "hasCapacity": 100,
    "personHasCityOfDeath": 100,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def value_key(value: str, numeric: bool) -> str:
    if numeric:
        parsed = parse_float(value)
        if parsed is not None:
            return f"{parsed:.8g}"
    return normalize_string(str(value))


def dedupe(values: list[str], numeric: bool) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value_key(value, numeric)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def keep_path(path: Path, marker: str, includes: list[str], excludes: list[str]) -> bool:
    text = str(path)
    lower = text.lower()
    if not text.endswith(".responses.jsonl"):
        return False
    if marker.lower() not in lower:
        return False
    if includes and not any(item in text for item in includes):
        return False
    if any(item in text for item in excludes):
        return False
    return True


def parse_saved_response_row(row: dict[str, Any]) -> list[str]:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(raw_content(row))
    relation = row.get("Relation")
    if relation in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in parsed):
        parsed = parse_numeric_candidates(raw_content(row))
    return [str(value) for value in parsed if str(value).strip()]


def predictions_from_response_file(
    path: Path,
    *,
    relation: str,
    thresholds: list[float],
    min_counts: list[int],
) -> list[list[dict[str, Any]]]:
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    meta: dict[tuple[int, str, str], dict[str, str]] = {}
    for row in read_jsonl(path):
        if row.get("Relation") != relation:
            continue
        key = (int(row.get("row_index", 0)), row["SubjectEntity"], relation)
        grouped[key].append(parse_saved_response_row(row))
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": relation}
    if not grouped:
        return []

    outputs: list[list[dict[str, Any]]] = []
    for threshold in thresholds:
        for min_count in min_counts:
            rows = []
            for key in sorted(grouped):
                rows.append(
                    prediction_row(
                        meta[key],
                        aggregate_samples(relation, grouped[key], threshold, min_count),
                    )
                )
            outputs.append(rows)
    return outputs


def build_votes(
    runs: Path,
    *,
    relation: str,
    marker: str,
    thresholds: list[float],
    min_counts: list[int],
    includes: list[str],
    excludes: list[str],
) -> tuple[dict[tuple[str, str], dict[str, dict[str, Any]]], list[str]]:
    files = sorted(path for path in runs.glob("**/*.responses.jsonl") if keep_path(path, marker, includes, excludes))
    numeric = relation in NUMERIC_RELATIONS
    votes: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    used_files: list[str] = []
    for path in files:
        variants = predictions_from_response_file(path, relation=relation, thresholds=thresholds, min_counts=min_counts)
        if not variants:
            continue
        file_added = False
        per_file_values: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
        for rows in variants:
            if sum(1 for row in rows if row.get("Relation") == relation) < RELATION_COUNTS[relation]:
                continue
            for row in rows:
                if row.get("Relation") != relation:
                    continue
                for value in canonical_objects(row):
                    key = value_key(value, numeric)
                    if key:
                        per_file_values[row_key(row)][key] = value
        for key, values in per_file_values.items():
            for object_key, surface in values.items():
                votes[key].setdefault(object_key, {"surface": surface, "sources": set()})["sources"].add(str(path))
                file_added = True
        if file_added:
            used_files.append(str(path))
    return votes, used_files


def consensus_values(
    votes: dict[tuple[str, str], dict[str, dict[str, Any]]],
    key: tuple[str, str],
    *,
    min_sources: int,
) -> list[str]:
    return [item["surface"] for item in votes.get(key, {}).values() if len(item["sources"]) >= min_sources]


def choose(old: list[str], consensus: list[str], mode: str, numeric: bool) -> list[str]:
    consensus = dedupe(consensus, numeric)
    if mode == "fallback_empty":
        return consensus if not old and consensus else old
    if mode == "fallback_nonempty":
        return consensus if consensus else old
    if mode == "union":
        return dedupe(old + consensus, numeric)
    if mode == "intersection":
        consensus_keys = {value_key(value, numeric) for value in consensus}
        return [value for value in old if value_key(value, numeric) in consensus_keys]
    if mode == "replace_covered":
        return consensus if consensus else old
    if mode == "standalone":
        return consensus
    raise ValueError(mode)


def score_train_thresholds(
    train_rows: list[dict[str, Any]],
    votes: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    relation: str,
    min_sources_values: list[int],
) -> list[dict[str, Any]]:
    numeric = relation in NUMERIC_RELATIONS
    relation_rows = [row for row in train_rows if row["Relation"] == relation]
    results = []
    for min_sources in min_sources_values:
        predictions = []
        covered = 0
        for row in relation_rows:
            consensus = consensus_values(votes, row_key(row), min_sources=min_sources)
            covered += bool(consensus)
            predictions.append(prediction_row(row, dedupe(consensus, numeric)))
        summary = evaluate_matching_predictions(predictions, relation_rows)[relation]
        results.append(
            {
                "min_sources": min_sources,
                "covered": covered,
                "rows": len(relation_rows),
                "macro_f1": summary["macro-f1"],
                "macro_p": summary["macro-p"],
                "macro_r": summary["macro-r"],
                "avg_preds": summary["avg. #preds"],
                "empty": summary["#empty preds"],
            }
        )
    results.sort(key=lambda row: (row["macro_f1"], row["macro_p"], row["covered"]), reverse=True)
    return results


def apply_validation_policy(
    baseline_rows: list[dict[str, Any]],
    votes: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    relation: str,
    min_sources: int,
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    numeric = relation in NUMERIC_RELATIONS
    rows = deepcopy(baseline_rows)
    changes = []
    for row in rows:
        if row.get("Relation") != relation:
            continue
        old = canonical_objects(row)
        consensus = consensus_values(votes, row_key(row), min_sources=min_sources)
        new = choose(old, consensus, mode, numeric)
        if new == old:
            continue
        row["ObjectEntities"] = new
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": relation,
                "min_sources": min_sources,
                "mode": mode,
                "old": old,
                "consensus": dedupe(consensus, numeric),
                "new": new,
            }
        )
    return rows, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--runs", type=Path, default=Path("runs/api_smoke"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relation", choices=sorted(RELATION_COUNTS), required=True)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--include-substring", action="append", default=[])
    parser.add_argument("--exclude-substring", action="append", default=[])
    parser.add_argument("--thresholds", type=float, nargs="*", default=[0.0, 0.25, 0.5, 0.67, 1.0])
    parser.add_argument("--min-counts", type=int, nargs="*", default=[1, 2, 3])
    parser.add_argument("--min-sources", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6, 8, 10])
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["fallback_empty", "fallback_nonempty", "union", "intersection", "replace_covered"],
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = read_jsonl(args.train)
    val_gold = read_jsonl(args.val_gold)
    baseline_rows = read_jsonl(args.baseline)
    baseline_summary = evaluate_predictions(baseline_rows, val_gold)

    votes, used_files = build_votes(
        args.runs,
        relation=args.relation,
        marker=args.marker,
        thresholds=args.thresholds,
        min_counts=args.min_counts,
        includes=args.include_substring,
        excludes=args.exclude_substring,
    )
    train_results = score_train_thresholds(train_rows, votes, relation=args.relation, min_sources_values=args.min_sources)
    selected = train_results[0]

    validation_results = []
    for mode in args.modes:
        candidate, changes = apply_validation_policy(
            baseline_rows,
            votes,
            relation=args.relation,
            min_sources=selected["min_sources"],
            mode=mode,
        )
        stem = f"{args.relation}_{args.marker}_trainselected_src{selected['min_sources']}_{mode}"
        output = args.output_dir / f"{stem}.jsonl"
        summary_path = args.output_dir / f"{stem}.summary.json"
        changes_path = args.output_dir / f"{stem}.changes.json"
        write_jsonl(output, candidate)
        summary = evaluate_predictions(candidate, val_gold)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        validation_results.append(
            {
                "mode": mode,
                "min_sources": selected["min_sources"],
                "changed_rows": len(changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "relation_f1": summary[args.relation]["macro-f1"],
                "relation_p": summary[args.relation]["macro-p"],
                "relation_r": summary[args.relation]["macro-r"],
                "output": str(output),
                "summary": str(summary_path),
                "changes": str(changes_path),
                "sha256": {
                    "output": sha256(output),
                    "summary": sha256(summary_path),
                    "changes": sha256(changes_path),
                },
            }
        )
    validation_results.sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)

    report = {
        "experiment": "train_gated_saved_response_consensus",
        "rules_guardrail": "Train labels select only min_sources through standalone released-train consensus scoring. Validation labels are used only for reporting after selection. No hidden/test labels, web/KB/RAG/retrieval, fine-tuning, model calls, or external facts are used.",
        "relation": args.relation,
        "marker": args.marker,
        "include_substring": args.include_substring,
        "exclude_substring": args.exclude_substring,
        "thresholds": args.thresholds,
        "min_counts": args.min_counts,
        "min_sources": args.min_sources,
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": baseline_summary[args.relation]["macro-f1"],
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "val_gold": str(args.val_gold),
        "val_gold_sha256": sha256(args.val_gold),
        "used_file_count": len(used_files),
        "used_files": used_files,
        "train_results": train_results,
        "selected_by_train": selected,
        "validation_results_for_fixed_train_selection": validation_results,
    }
    best = validation_results[0]
    report["decision"] = (
        "candidate_for_review"
        if best["macro_f1"] > baseline_summary["*** All Relations ***"]["macro-f1"] and best["changed_rows"]
        else "rejected/no promotion"
    )
    report_path = args.output_dir / f"{args.relation}_{args.marker}_train_gated_consensus_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "selected": selected, "top_validation": validation_results[:5]}, indent=2))


if __name__ == "__main__":
    main()
