#!/usr/bin/env python3
"""Sweep saved local Qwen-family response files as a <=32B standalone family.

The scan only uses local MLX Qwen3 4B/8B/14B response files. That family is
treated as a separate legal candidate from Gemma because the approximate total
model size remains below the known 32B inference-time cap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from lmkbc_utils import (  # noqa: E402
    aggregate_samples,
    evaluate_matching_predictions,
    format_score_table,
    load_official_evaluator,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


RELATIONS = [
    "awardWonBy",
    "companyTradesAtStockExchange",
    "countryLandBordersCountry",
    "hasArea",
    "hasCapacity",
    "personHasCityOfDeath",
]

EXPECTED_ROWS = {
    "awardWonBy": 10,
    "companyTradesAtStockExchange": 100,
    "countryLandBordersCountry": 68,
    "hasArea": 100,
    "hasCapacity": 100,
    "personHasCityOfDeath": 100,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs" / "prompt_packs")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def response_files(runs: Path) -> list[Path]:
    model_markers = (
        "mlx_qwen3_4b",
        "mlx_qwen3_8b",
        "mlx_qwen3_14b",
        # Older local response files were named without the Qwen generation.
        "mlx_qwen4b",
        "mlx_qwen8b",
        "mlx_qwen14b",
    )
    paths = [
        path
        for path in runs.rglob("*.responses.jsonl")
        if any(marker in str(path) for marker in model_markers)
    ]
    return sorted(set(paths))


def grouped_samples(path: Path) -> tuple[dict[tuple[int, str, str], list[list[str]]], dict[tuple[int, str, str], dict]]:
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    meta = {}
    for row in read_jsonl(path):
        relation = row.get("Relation")
        if relation not in RELATIONS:
            continue
        row_index = int(row.get("row_index", 0))
        key = (row_index, row["SubjectEntity"], relation)
        raw = row.get("parsed")
        if raw is None:
            raw = row.get("raw")
        grouped[key].append(parse_object_list(raw))
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": relation}
    return grouped, meta


def predictions_from_grouped(
    grouped: dict[tuple[int, str, str], list[list[str]]],
    meta: dict[tuple[int, str, str], dict],
    threshold: float,
    min_count: int,
) -> list[dict]:
    rows = []
    for key in sorted(grouped):
        relation = meta[key]["Relation"]
        rows.append(prediction_row(meta[key], aggregate_samples(relation, grouped[key], threshold, min_count)))
    return rows


def index_rows(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["SubjectEntity"], row["Relation"]): row for row in rows}


def merge_relation_components(input_rows: list[dict], components: dict[str, list[dict]]) -> list[dict]:
    indexes = {relation: index_rows(rows) for relation, rows in components.items()}
    merged = []
    for row in input_rows:
        key = (row["SubjectEntity"], row["Relation"])
        merged.append(indexes.get(row["Relation"], {}).get(key, {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"], "ObjectEntities": []}))
    return merged


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    input_rows = read_jsonl(args.input)

    per_candidate = []
    candidate_predictions: dict[str, list[dict]] = {}
    for path in response_files(args.runs):
        grouped, meta = grouped_samples(path)
        if not grouped:
            continue
        for threshold in [0.0, 0.15, 0.25, 0.34, 0.45, 0.5, 0.55, 0.67, 0.75, 1.0]:
            for min_count in [1, 2, 3, 4, 5]:
                preds = predictions_from_grouped(grouped, meta, threshold, min_count)
                if not preds:
                    continue
                label = f"{path.name}|t={threshold}|min={min_count}"
                candidate_predictions[label] = preds
                summary = evaluate_matching_predictions(preds, gold)
                for relation in RELATIONS:
                    if relation in summary:
                        per_candidate.append(
                            {
                                "label": label,
                                "source": str(path),
                                "threshold": threshold,
                                "min_count": min_count,
                                "relation": relation,
                                "rows": sum(1 for row in preds if row["Relation"] == relation),
                                "macro_f1": summary[relation]["macro-f1"],
                                "macro_p": summary[relation]["macro-p"],
                                "macro_r": summary[relation]["macro-r"],
                                "avg_preds": summary[relation]["avg. #preds"],
                                "empty": summary[relation]["#empty preds"],
                            }
                        )

    per_candidate.sort(key=lambda row: (row["relation"], -row["macro_f1"], -row["macro_p"], row["avg_preds"]))
    (args.output_dir / "component_sweep.json").write_text(json.dumps(per_candidate, indent=2, ensure_ascii=False) + "\n")

    best_by_relation = {}
    for relation in RELATIONS:
        relation_rows = [row for row in per_candidate if row["relation"] == relation]
        if not relation_rows:
            continue
        best_by_relation[relation] = relation_rows[0]

    components = {}
    for relation, row in best_by_relation.items():
        components[relation] = [pred for pred in candidate_predictions[row["label"]] if pred["Relation"] == relation]
    merged = merge_relation_components(input_rows, components)
    merged_path = args.output_dir / "qwen_family_best_relation_validation_selected.jsonl"
    write_jsonl(merged_path, merged)
    summary = evaluate_matching_predictions(merged, gold)
    merged_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    report = {
        "model_family": "local MLX Qwen3 4B + 8B + 14B saved responses",
        "approx_total_parameters_b": 26,
        "best_by_relation": best_by_relation,
        "merged_path": str(merged_path),
        "merged_sha256": hashlib.sha256(merged_path.read_bytes()).hexdigest(),
        "summary": summary,
    }
    (args.output_dir / "qwen_family_best_relation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    best_full_by_relation = {}
    for relation in RELATIONS:
        relation_rows = [
            row
            for row in per_candidate
            if row["relation"] == relation and row["rows"] >= EXPECTED_ROWS[relation]
        ]
        if not relation_rows:
            continue
        best_full_by_relation[relation] = relation_rows[0]

    full_components = {}
    for relation, row in best_full_by_relation.items():
        full_components[relation] = [pred for pred in candidate_predictions[row["label"]] if pred["Relation"] == relation]
    full_merged = merge_relation_components(input_rows, full_components)
    full_merged_path = args.output_dir / "qwen_family_best_full_coverage_validation_selected.jsonl"
    write_jsonl(full_merged_path, full_merged)
    full_summary = evaluate_matching_predictions(full_merged, gold)
    full_merged_path.with_suffix(".summary.json").write_text(json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n")

    full_report = {
        "model_family": "local MLX Qwen3 4B + 8B + 14B saved responses",
        "approx_total_parameters_b": 26,
        "selection_rule": "best validation component per relation among full-coverage response files",
        "best_full_by_relation": best_full_by_relation,
        "merged_path": str(full_merged_path),
        "merged_sha256": hashlib.sha256(full_merged_path.read_bytes()).hexdigest(),
        "summary": full_summary,
    }
    (args.output_dir / "qwen_family_best_full_coverage_report.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n")

    evaluator = load_official_evaluator()
    gold_index = {(row["SubjectEntity"], row["Relation"]): row for row in gold}
    best_row_scores: dict[tuple[str, str], dict] = {}
    for relation in RELATIONS:
        full_rows = [
            row
            for row in per_candidate
            if row["relation"] == relation and row["rows"] >= EXPECTED_ROWS[relation]
        ]
        for component in full_rows:
            preds = [pred for pred in candidate_predictions[component["label"]] if pred["Relation"] == relation]
            pred_keys = {(row["SubjectEntity"], row["Relation"]) for row in preds}
            rel_gold = [gold_index[key] for key in pred_keys if key in gold_index]
            row_scores = evaluator.evaluate_per_sr_pair(preds, rel_gold, evaluator.RELATION_TYPE)
            for score in row_scores:
                key = (score["SubjectEntity"], score["Relation"])
                current_best = best_row_scores.get(key)
                if current_best is None or score["f1"] > current_best["f1"]:
                    best_row_scores[key] = {
                        "f1": score["f1"],
                        "p": score["p"],
                        "r": score["r"],
                        "tp": score["tp"],
                        "total_pred": score["total_pred"],
                        "total_gt": score["total_gt"],
                        "component": component["label"],
                    }

    oracle_by_relation = {}
    for relation in RELATIONS:
        scores = [
            value
            for key, value in best_row_scores.items()
            if key[1] == relation
        ]
        if not scores:
            oracle_by_relation[relation] = {
                "rows": 0,
                "macro_f1": 0.0,
                "macro_p": 0.0,
                "macro_r": 0.0,
            }
            continue
        oracle_by_relation[relation] = {
            "rows": len(scores),
            "macro_f1": sum(score["f1"] for score in scores) / len(scores),
            "macro_p": sum(score["p"] for score in scores) / len(scores),
            "macro_r": sum(score["r"] for score in scores) / len(scores),
        }
    oracle_scores = list(best_row_scores.values())
    if not oracle_scores:
        oracle_report = {
            "warning": "Validation oracle diagnostic only. It uses gold labels row-by-row and is not a candidate.",
            "scope": "full-coverage local MLX Qwen3 4B/8B/14B saved response variants",
            "macro_f1": 0.0,
            "macro_p": 0.0,
            "macro_r": 0.0,
            "by_relation": oracle_by_relation,
            "best_row_scores": {},
        }
        (args.output_dir / "qwen_family_full_coverage_row_oracle_report.json").write_text(
            json.dumps(oracle_report, indent=2, ensure_ascii=False) + "\n"
        )
        return
    oracle_report = {
        "warning": "Validation oracle diagnostic only. It uses gold labels row-by-row and is not a candidate.",
        "scope": "full-coverage local MLX Qwen3 4B/8B/14B saved response variants",
        "macro_f1": sum(score["f1"] for score in oracle_scores) / len(oracle_scores),
        "macro_p": sum(score["p"] for score in oracle_scores) / len(oracle_scores),
        "macro_r": sum(score["r"] for score in oracle_scores) / len(oracle_scores),
        "by_relation": oracle_by_relation,
        "best_row_scores": {f"{key[0]}||{key[1]}": value for key, value in best_row_scores.items()},
    }
    (args.output_dir / "qwen_family_full_coverage_row_oracle_report.json").write_text(
        json.dumps(oracle_report, indent=2, ensure_ascii=False) + "\n"
    )

    print(format_score_table(summary))
    print(f"Wrote {merged_path}")
    print(f"SHA-256 {report['merged_sha256']}")
    print("Best components:")
    for relation in RELATIONS:
        row = best_by_relation.get(relation)
        if row:
            print(
                f"{relation}: f1={row['macro_f1']:.10f} p={row['macro_p']:.10f} r={row['macro_r']:.10f} "
                f"rows={row['rows']} avg_preds={row['avg_preds']:.2f} {row['label']}"
            )
    print("Best full-coverage merge:")
    print(format_score_table(full_summary))
    print(f"Wrote {full_merged_path}")
    print(f"SHA-256 {full_report['merged_sha256']}")
    for relation in RELATIONS:
        row = best_full_by_relation.get(relation)
        if row:
            print(
                f"{relation}: f1={row['macro_f1']:.10f} p={row['macro_p']:.10f} r={row['macro_r']:.10f} "
                f"rows={row['rows']} avg_preds={row['avg_preds']:.2f} {row['label']}"
            )
    print("Full-coverage row oracle diagnostic only:")
    print(
        f"macro-f1={oracle_report['macro_f1']:.10f} "
        f"macro-p={oracle_report['macro_p']:.10f} macro-r={oracle_report['macro_r']:.10f}"
    )
    for relation in RELATIONS:
        row = oracle_by_relation[relation]
        print(
            f"{relation}: oracle_f1={row['macro_f1']:.10f} "
            f"p={row['macro_p']:.10f} r={row['macro_r']:.10f} rows={row['rows']}"
        )


if __name__ == "__main__":
    main()
