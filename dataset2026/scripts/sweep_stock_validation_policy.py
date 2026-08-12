#!/usr/bin/env python3
"""Sweep validation policies for same-model stock-exchange responses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    aggregate_samples,
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]
RELATION = "companyTradesAtStockExchange"
DEFAULT_BASELINE = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260626_award_malformed_bracket_cleanup"
    / "drop_unbalanced_bracket_short_quote_artifacts.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_stock_validation_policy"


SOURCES = {
    "stock_direct_val_s1": ROOT / "runs/api_smoke/scads_20260626_stock_validation_packs/stock_direct_val_s1.responses.jsonl",
    "stock_nullable_val_s1": ROOT / "runs/api_smoke/scads_20260626_stock_validation_packs/stock_nullable_val_s1.responses.jsonl",
    "stock_hard_direct_val_s3": ROOT / "runs/api_smoke/scads_20260626_area_thinking_stock_hard_scout/stock_zero_f1_direct_val_s3.responses.jsonl",
    "stock_hard_nullable_val_s3": ROOT / "runs/api_smoke/scads_20260626_area_thinking_stock_hard_scout/stock_zero_f1_nullable_val_s3.responses.jsonl",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dedupe(values: list[str]) -> list[str]:
    out = []
    seen = set()
    for value in values:
        norm = normalize_string(str(value))
        if norm and norm not in seen:
            seen.add(norm)
            out.append(str(value))
    return out


def choose(old: list[str], new: list[str], mode: str) -> list[str]:
    if mode == "replace_covered":
        return new
    if mode == "fallback_empty":
        return new if not old and new else old
    if mode == "fallback_nonempty":
        return new if new else old
    if mode == "union":
        return dedupe(old + new)
    if mode == "intersection":
        new_keys = {normalize_string(value) for value in new}
        return [value for value in old if normalize_string(value) in new_keys]
    raise ValueError(mode)


def import_response_file(responses: Path, output_dir: Path, min_count: int, threshold: float) -> Path:
    rows = read_jsonl(responses)
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    meta: dict[tuple[int, str, str], dict[str, str]] = {}
    raw_rows = []
    for row in rows:
        raw = raw_content(row)
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(raw)
        key = (int(row["row_index"]), row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}
        raw_rows.append(
            {
                "request_id": row.get("request_id"),
                "row_index": row.get("row_index"),
                "sample_index": row.get("sample_index"),
                "SubjectEntity": row.get("SubjectEntity"),
                "Relation": row.get("Relation"),
                "raw": raw,
                "parsed": parsed,
            }
        )

    predictions = []
    for key, samples in sorted(grouped.items()):
        predictions.append(
            {
                **meta[key],
                "ObjectEntities": aggregate_samples(meta[key]["Relation"], samples, threshold, min_count),
            }
        )

    run_dir = output_dir / "imported" / f"{responses.stem}_min{min_count}_t{str(threshold).replace('.', 'p')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "raw.jsonl", raw_rows)
    predictions_path = run_dir / "predictions.jsonl"
    write_jsonl(predictions_path, predictions)
    return predictions_path


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "mode", "old_count", "source_count", "new_count", "old", "source", "new"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def apply_component(
    baseline_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    component_index = {(row["SubjectEntity"], row["Relation"]): row for row in component_rows}
    rows = deepcopy(baseline_rows)
    changes = []
    for row in rows:
        if row["Relation"] != RELATION:
            continue
        key = (row["SubjectEntity"], row["Relation"])
        if key not in component_index:
            continue
        old = canonical_objects(row)
        source = canonical_objects(component_index[key])
        new = choose(old, source, mode)
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "mode": mode,
                    "old_count": len(old),
                    "source_count": len(source),
                    "new_count": len(new),
                    "old": "|".join(old),
                    "source": "|".join(source),
                    "new": "|".join(new),
                }
            )
    return rows, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_stock_f1": baseline_summary[RELATION]["macro-f1"],
        "sources": {},
        "candidates": [],
    }

    for label, responses in SOURCES.items():
        if not responses.exists():
            report["sources"][label] = {"missing": str(responses)}
            continue
        response_rows = read_jsonl(responses)
        report["sources"][label] = {
            "responses": str(responses),
            "responses_sha256": sha256(responses),
            "response_rows": len(response_rows),
            "covered_rows": len({(row["SubjectEntity"], row["Relation"]) for row in response_rows}),
        }
        for min_count in [1]:
            for threshold in [0.0, 0.45, 1.0]:
                predictions_path = import_response_file(responses, args.output_dir, min_count, threshold)
                component_rows = read_jsonl(predictions_path)
                for mode in ["replace_covered", "fallback_empty", "fallback_nonempty", "union", "intersection"]:
                    candidate_rows, changes = apply_component(baseline_rows, component_rows, mode)
                    name = f"{label}_min{min_count}_t{str(threshold).replace('.', 'p')}_{mode}"
                    candidate_path = args.output_dir / f"{name}.jsonl"
                    changes_path = args.output_dir / f"{name}.changes.tsv"
                    write_jsonl(candidate_path, candidate_rows)
                    write_tsv(changes_path, changes)
                    summary = evaluate_predictions(candidate_rows, gold_rows)
                    report["candidates"].append(
                        {
                            "name": name,
                            "source": label,
                            "min_count": min_count,
                            "threshold": threshold,
                            "mode": mode,
                            "predictions": str(predictions_path),
                            "candidate": str(candidate_path),
                            "changes": str(changes_path),
                            "changed_rows": len(changes),
                            "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                            "stock_f1": summary[RELATION]["macro-f1"],
                            "stock_p": summary[RELATION]["macro-p"],
                            "stock_r": summary[RELATION]["macro-r"],
                            "delta_macro_f1": summary["*** All Relations ***"]["macro-f1"]
                            - baseline_summary["*** All Relations ***"]["macro-f1"],
                            "delta_stock_f1": summary[RELATION]["macro-f1"] - baseline_summary[RELATION]["macro-f1"],
                            "sha256": {
                                "predictions": sha256(predictions_path),
                                "candidate": sha256(candidate_path),
                                "changes": sha256(changes_path),
                            },
                        }
                    )

    report["candidates"].sort(key=lambda row: (row["macro_f1"], row["stock_f1"]), reverse=True)
    report_path = args.output_dir / "stock_validation_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"baseline_macro_f1 {report['baseline_macro_f1']:.10f}")
    print("top candidates:")
    for row in report["candidates"][:12]:
        print(
            f"{row['name']} macro={row['macro_f1']:.10f} delta={row['delta_macro_f1']:+.10f} "
            f"stock={row['stock_f1']:.10f} changed={row['changed_rows']}"
        )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
