#!/usr/bin/env python3
"""Scan saved Gemma response files for reusable same-model signal.

This script builds two diagnostics:

1. best full-coverage relation components from saved Gemma response files;
2. a validation row oracle over those full-coverage components.

The oracle is explicitly not a candidate because it uses validation labels
row-by-row. Its purpose is to show whether saved Gemma outputs contain enough
raw correct signal to justify more verifier/selector work.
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
    parser.add_argument("--runs", type=Path, default=ROOT / "runs" / "api_smoke")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def looks_like_gemma_file(path: Path) -> bool:
    text = str(path)
    if not text.endswith(".responses.jsonl"):
        return False
    return "gemma" in text.lower() or "scads_20260625" in text or "scads_20260623_relentless" in text


def response_files(root: Path) -> list[Path]:
    return sorted(path for path in root.glob("**/*.responses.jsonl") if looks_like_gemma_file(path))


def grouped_samples(path: Path) -> tuple[dict[tuple[int, str, str], list[list[str]]], dict[tuple[int, str, str], dict]]:
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    meta = {}
    for row in read_jsonl(path):
        relation = row.get("Relation")
        if relation not in RELATIONS:
            continue
        model = str(row.get("model", ""))
        if model and "gemma" not in model.lower():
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


def has_matching_gold(preds: list[dict], gold_index: set[tuple[str, str]]) -> bool:
    return any((row["SubjectEntity"], row["Relation"]) in gold_index for row in preds)


def merge_relation_components(input_rows: list[dict], components: dict[str, list[dict]]) -> list[dict]:
    indexes = {relation: index_rows(rows) for relation, rows in components.items()}
    merged = []
    for row in input_rows:
        key = (row["SubjectEntity"], row["Relation"])
        merged.append(
            indexes.get(row["Relation"], {}).get(
                key,
                {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"], "ObjectEntities": []},
            )
        )
    return merged


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    input_rows = read_jsonl(args.input)
    gold_keys = {(row["SubjectEntity"], row["Relation"]) for row in gold}

    per_candidate = []
    candidate_predictions: dict[str, list[dict]] = {}
    files = response_files(args.runs)
    for path in files:
        grouped, meta = grouped_samples(path)
        if not grouped:
            continue
        for threshold in [0.0, 0.15, 0.25, 0.34, 0.45, 0.5, 0.55, 0.67, 0.75, 1.0]:
            for min_count in [1, 2, 3, 4, 5]:
                preds = predictions_from_grouped(grouped, meta, threshold, min_count)
                if not preds:
                    continue
                if not has_matching_gold(preds, gold_keys):
                    continue
                label = f"{path.relative_to(ROOT)}|t={threshold}|min={min_count}"
                candidate_predictions[label] = preds
                summary = evaluate_matching_predictions(preds, gold)
                for relation in RELATIONS:
                    if relation not in summary:
                        continue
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

    best_full_by_relation = {}
    for relation in RELATIONS:
        relation_rows = [
            row for row in per_candidate if row["relation"] == relation and row["rows"] >= EXPECTED_ROWS[relation]
        ]
        if relation_rows:
            best_full_by_relation[relation] = relation_rows[0]

    full_components = {}
    for relation, row in best_full_by_relation.items():
        full_components[relation] = [pred for pred in candidate_predictions[row["label"]] if pred["Relation"] == relation]
    full_merged = merge_relation_components(input_rows, full_components)
    full_merged_path = args.output_dir / "gemma_saved_best_full_coverage_validation_selected.jsonl"
    write_jsonl(full_merged_path, full_merged)
    full_summary = evaluate_matching_predictions(full_merged, gold)
    full_merged_path.with_suffix(".summary.json").write_text(json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n")

    evaluator = load_official_evaluator()
    gold_index = {(row["SubjectEntity"], row["Relation"]): row for row in gold}
    best_row_scores: dict[tuple[str, str], dict] = {}
    for relation in RELATIONS:
        full_rows = [
            row for row in per_candidate if row["relation"] == relation and row["rows"] >= EXPECTED_ROWS[relation]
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
        scores = [value for key, value in best_row_scores.items() if key[1] == relation]
        oracle_by_relation[relation] = {
            "rows": len(scores),
            "macro_f1": sum(score["f1"] for score in scores) / len(scores),
            "macro_p": sum(score["p"] for score in scores) / len(scores),
            "macro_r": sum(score["r"] for score in scores) / len(scores),
        }
    oracle_scores = list(best_row_scores.values())
    oracle_report = {
        "warning": "Validation oracle diagnostic only. It uses gold labels row-by-row and is not a candidate.",
        "files_scanned": [str(path) for path in files],
        "macro_f1": sum(score["f1"] for score in oracle_scores) / len(oracle_scores),
        "macro_p": sum(score["p"] for score in oracle_scores) / len(oracle_scores),
        "macro_r": sum(score["r"] for score in oracle_scores) / len(oracle_scores),
        "by_relation": oracle_by_relation,
        "best_row_scores": {f"{key[0]}||{key[1]}": value for key, value in best_row_scores.items()},
    }
    (args.output_dir / "gemma_saved_full_coverage_row_oracle_report.json").write_text(
        json.dumps(oracle_report, indent=2, ensure_ascii=False) + "\n"
    )

    report = {
        "files_scanned": [str(path) for path in files],
        "best_full_by_relation": best_full_by_relation,
        "merged_path": str(full_merged_path),
        "merged_sha256": hashlib.sha256(full_merged_path.read_bytes()).hexdigest(),
        "summary": full_summary,
        "oracle_report": str(args.output_dir / "gemma_saved_full_coverage_row_oracle_report.json"),
        "oracle_macro_f1": oracle_report["macro_f1"],
    }
    (args.output_dir / "gemma_saved_signal_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print(format_score_table(full_summary))
    print(f"Wrote {full_merged_path}")
    print(f"SHA-256 {report['merged_sha256']}")
    print("Best full-coverage components:")
    for relation in RELATIONS:
        row = best_full_by_relation.get(relation)
        if row:
            print(
                f"{relation}: f1={row['macro_f1']:.10f} p={row['macro_p']:.10f} r={row['macro_r']:.10f} "
                f"rows={row['rows']} avg_preds={row['avg_preds']:.2f} {row['label']}"
            )
    print("Row oracle diagnostic only:")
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
