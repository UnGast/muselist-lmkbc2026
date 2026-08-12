#!/usr/bin/env python3
"""Sweep fixed validation policies for broader same-model Gemma response modes."""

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
    NUMERIC_RELATIONS,
    aggregate_samples,
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "runs" / "api_smoke" / "scads_20260625_latest_area_scale_variant_sweep" / "area_scale_0p1_min1_max100_append_cap3.jsonl"
DEFAULT_GOLD = ROOT / "data" / "val.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_broader_gemma_validation_policy"

SOURCES = {
    "border_hard_direct_val_s3": {
        "relation": "countryLandBordersCountry",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_border_hard_scout" / "border_zero_f1_direct_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "current_validation_border_zero_f1_gold_nonempty",
    },
    "border_hard_consensus_val_s3": {
        "relation": "countryLandBordersCountry",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_border_hard_scout" / "border_zero_f1_consensus_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "current_validation_border_zero_f1_gold_nonempty",
    },
    "area_single_s3": {
        "relation": "hasArea",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260625_area_single" / "area_single_s3.responses.jsonl",
        "min_counts": [1],
        "validation_scope": "full",
    },
    "area_single_val_s1": {
        "relation": "hasArea",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_validation_packs" / "area_single_val_s1.responses.jsonl",
        "min_counts": [1],
        "validation_scope": "full_current_validation",
    },
    "area_single_val_s3_recheck": {
        "relation": "hasArea",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_single_recheck_packs" / "area_single_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "full_current_validation",
    },
    "area_precision_recall_val_s3": {
        "relation": "hasArea",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_precision_recall_packs" / "area_precision_recall_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "full_current_validation",
    },
    "capacity_context_s1": {
        "relation": "hasCapacity",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260625_robust" / "capacity_context.responses.jsonl",
        "min_counts": [1],
        "validation_scope": "full",
    },
    "capacity_official_s3_first40": {
        "relation": "hasCapacity",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260625_capacity_official" / "capacity_official_first40_s3.responses.jsonl",
        "min_counts": [1],
        "validation_scope": "first40_only",
    },
    "capacity_context_val_s1": {
        "relation": "hasCapacity",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_capacity_validation_packs" / "capacity_context_val_s1.responses.jsonl",
        "min_counts": [1],
        "validation_scope": "full_current_validation",
    },
    "capacity_context_fewshot3_val_s1": {
        "relation": "hasCapacity",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_capacity_fewshot_packs" / "capacity_context_fewshot3_val_s1.responses.jsonl",
        "min_counts": [1],
        "validation_scope": "full_current_validation",
    },
    "capacity_official_val_s3": {
        "relation": "hasCapacity",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_capacity_validation_packs" / "capacity_official_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "full_current_validation",
    },
    "capacity_precision_recall_val_s3": {
        "relation": "hasCapacity",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_capacity_precision_recall_packs" / "capacity_precision_recall_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "full_current_validation",
    },
    "capacity_hard_precision_recall_val_s3": {
        "relation": "hasCapacity",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_capacity_hard_scout" / "capacity_zero_f1_precision_recall_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "current_validation_capacity_zero_f1_gold_nonempty",
    },
    "capacity_hard_official_val_s3": {
        "relation": "hasCapacity",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_capacity_hard_scout" / "capacity_zero_f1_official_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "current_validation_capacity_zero_f1_gold_nonempty",
    },
    "area_hard_precision_recall_val_s3": {
        "relation": "hasArea",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_area_hard_scout" / "area_zero_f1_precision_recall_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "current_validation_area_zero_f1_gold_nonempty",
    },
    "area_hard_single_val_s1": {
        "relation": "hasArea",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_area_hard_scout" / "area_zero_f1_single_val_s1.responses.jsonl",
        "min_counts": [1],
        "validation_scope": "current_validation_area_zero_f1_gold_nonempty",
    },
    "deathcity_place_recall_s3": {
        "relation": "personHasCityOfDeath",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260625_death_place_recall" / "deathcity_place_recall_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "full",
    },
    "deathcity_place_recall_fewshot2_val_s3": {
        "relation": "personHasCityOfDeath",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_death_place_recall_recheck_packs" / "deathcity_place_recall_fewshot2_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "full_current_validation",
    },
    "deathcity_strict_s5": {
        "relation": "personHasCityOfDeath",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260625_robust" / "deathcity_strict_s5.responses.jsonl",
        "min_counts": [1, 2, 3, 4, 5],
        "validation_scope": "full",
    },
    "deathcity_precision_recall_val_s3": {
        "relation": "personHasCityOfDeath",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_death_precision_recall_packs" / "deathcity_precision_recall_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "full_current_validation",
    },
    "death_hard_precision_recall_val_s3": {
        "relation": "personHasCityOfDeath",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_death_hard_scout" / "death_zero_f1_precision_recall_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "current_validation_death_zero_f1_gold_nonempty",
    },
    "death_hard_strict_val_s3": {
        "relation": "personHasCityOfDeath",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_death_hard_scout" / "death_zero_f1_strict_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "current_validation_death_zero_f1_gold_nonempty",
    },
    "death_hard_place_recall_val_s3": {
        "relation": "personHasCityOfDeath",
        "responses": ROOT / "runs" / "api_smoke" / "scads_20260626_area_thinking_death_hard_scout" / "death_zero_f1_place_recall_val_s3.responses.jsonl",
        "min_counts": [1, 2, 3],
        "validation_scope": "current_validation_death_zero_f1_gold_nonempty",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_response_file(responses: Path, output_dir: Path, min_count: int) -> Path:
    rows = read_jsonl(responses)
    raw_rows = []
    grouped = defaultdict(list)
    meta = {}
    for row in rows:
        raw = raw_content(row)
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(raw)
        if row["Relation"] in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in parsed):
            parsed = parse_numeric_candidates(raw)
        raw_rows.append(
            {
                "request_id": row.get("request_id"),
                "row_index": row["row_index"],
                "sample_index": row["sample_index"],
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "raw": raw,
                "parsed": parsed,
            }
        )
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}

    predictions = []
    for key, samples in sorted(grouped.items()):
        relation = meta[key]["Relation"]
        predictions.append(prediction_row(meta[key], aggregate_samples(relation, samples, None, min_count)))

    run_dir = output_dir / "imported" / f"{responses.stem}_min{min_count}"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "raw.jsonl", raw_rows)
    predictions_path = run_dir / "predictions.jsonl"
    write_jsonl(predictions_path, predictions)
    return predictions_path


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
    raise ValueError(f"Unknown mode: {mode}")


def apply_component(
    baseline_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
    relation: str,
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    component_index = {(row["SubjectEntity"], row["Relation"]): row for row in component_rows}
    rows = deepcopy(baseline_rows)
    changes = []
    for row in rows:
        if row["Relation"] != relation:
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
                    "Relation": row["Relation"],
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


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "Relation", "mode", "old_count", "source_count", "new_count", "old", "source", "new"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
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
        "baseline_relations": {
            relation: values["macro-f1"]
            for relation, values in baseline_summary.items()
            if relation != "*** All Relations ***"
        },
        "sources": {},
        "candidates": [],
    }

    modes = ["replace_covered", "fallback_empty", "fallback_nonempty", "union", "intersection"]
    for label, spec in SOURCES.items():
        relation = spec["relation"]
        responses = spec["responses"]
        if not responses.exists():
            report["sources"][label] = {"missing": str(responses)}
            continue
        source_rows = read_jsonl(responses)
        covered_subjects = {(row["SubjectEntity"], row["Relation"]) for row in source_rows}
        report["sources"][label] = {
            "responses": str(responses),
            "responses_sha256": sha256(responses),
            "relation": relation,
            "response_rows": len(source_rows),
            "covered_rows": len(covered_subjects),
            "validation_scope": spec["validation_scope"],
        }
        for min_count in spec["min_counts"]:
            predictions_path = import_response_file(responses, args.output_dir, min_count)
            component_rows = read_jsonl(predictions_path)
            for mode in modes:
                if relation in NUMERIC_RELATIONS and mode in {"intersection"}:
                    continue
                candidate_rows, changes = apply_component(baseline_rows, component_rows, relation, mode)
                candidate_name = f"{label}_min{min_count}_{mode}"
                candidate_path = args.output_dir / f"{candidate_name}.jsonl"
                changes_path = args.output_dir / f"{candidate_name}.changes.tsv"
                write_jsonl(candidate_path, candidate_rows)
                write_tsv(changes_path, changes)
                summary = evaluate_predictions(candidate_rows, gold_rows)
                report["candidates"].append(
                    {
                        "name": candidate_name,
                        "source": label,
                        "relation": relation,
                        "mode": mode,
                        "min_count": min_count,
                        "validation_scope": spec["validation_scope"],
                        "predictions": str(predictions_path),
                        "candidate": str(candidate_path),
                        "changes": str(changes_path),
                        "changed_rows": len(changes),
                        "sha256": {
                            "predictions": sha256(predictions_path),
                            "candidate": sha256(candidate_path),
                            "changes": sha256(changes_path),
                        },
                        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                        "relation_f1": summary[relation]["macro-f1"],
                        "relation_p": summary[relation]["macro-p"],
                        "relation_r": summary[relation]["macro-r"],
                        "delta_macro_f1": summary["*** All Relations ***"]["macro-f1"] - baseline_summary["*** All Relations ***"]["macro-f1"],
                        "delta_relation_f1": summary[relation]["macro-f1"] - baseline_summary[relation]["macro-f1"],
                    }
                )

    report["candidates"].sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)
    report_path = args.output_dir / "broader_gemma_validation_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(f"baseline_macro_f1 {report['baseline_macro_f1']:.10f}")
    print("top candidates:")
    for row in report["candidates"][:12]:
        print(
            f"{row['name']} macro={row['macro_f1']:.10f} "
            f"delta={row['delta_macro_f1']:+.10f} relation={row['relation_f1']:.10f} "
            f"changed={row['changed_rows']} scope={row['validation_scope']}"
        )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
