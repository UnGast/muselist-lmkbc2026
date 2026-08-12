#!/usr/bin/env python3
"""Evaluate individual source-form prompts and fixed consensus thresholds."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    aggregate_samples,
    evaluate_matching_predictions,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[int, str, str]:
    return row["row_index"], row["SubjectEntity"], row["Relation"]


def score_record(summary: dict[str, Any], relation: str, path: Path) -> dict[str, Any]:
    relation_score = summary[relation]
    return {
        "predictions": str(path),
        "predictions_sha256": sha256(path),
        "macro_f1": relation_score["macro-f1"],
        "macro_precision": relation_score["macro-p"],
        "macro_recall": relation_score["macro-r"],
        "avg_predictions": relation_score["avg. #preds"],
        "empty_predictions": relation_score["#empty preds"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant-field", default="source_form")
    args = parser.parse_args()

    response_rows = read_jsonl(args.responses)
    if not response_rows:
        raise SystemExit("No response rows")
    relations = {row["Relation"] for row in response_rows}
    if len(relations) != 1:
        raise SystemExit(f"Expected one relation, found {sorted(relations)}")
    relation = next(iter(relations))

    parsed_by_variant: dict[str, dict[tuple[int, str, str], list[str]]] = defaultdict(dict)
    metadata: dict[tuple[int, str, str], dict[str, str]] = {}
    errors = 0
    for row in response_rows:
        variant = str(row.get(args.variant_field, "")).strip()
        if not variant:
            raise SystemExit(f"Missing {args.variant_field} in {row.get('request_id')}")
        row_key = key(row)
        if row_key in parsed_by_variant[variant]:
            raise SystemExit(f"Duplicate variant {variant} for {row_key}")
        raw = raw_content(row)
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(raw)
        parsed_by_variant[variant][row_key] = [str(value) for value in parsed]
        metadata[row_key] = {
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
        }
        if row.get("error") or not raw:
            errors += 1

    variants = sorted(parsed_by_variant)
    expected_keys = set(metadata)
    for variant in variants:
        if set(parsed_by_variant[variant]) != expected_keys:
            missing = sorted(expected_keys - set(parsed_by_variant[variant]))
            raise SystemExit(f"Variant {variant} is missing {len(missing)} rows")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold_rows = read_jsonl(args.gold)
    report: dict[str, Any] = {
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "relation": relation,
        "variant_field": args.variant_field,
        "variants": variants,
        "response_count": len(response_rows),
        "subject_count": len(expected_keys),
        "errors_or_empty_raw": errors,
        "individual": {},
        "consensus": {},
    }
    policy_predictions: dict[str, dict[tuple[int, str, str], dict[str, Any]]] = {}

    for variant in variants:
        predictions = [
            prediction_row(metadata[row_key], parsed_by_variant[variant][row_key])
            for row_key in sorted(expected_keys)
        ]
        path = args.output_dir / f"{variant}.predictions.jsonl"
        write_jsonl(path, predictions)
        summary = evaluate_matching_predictions(predictions, gold_rows)
        summary_path = args.output_dir / f"{variant}.summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report["individual"][variant] = score_record(summary, relation, path)
        policy_predictions[variant] = {
            row_key: prediction for row_key, prediction in zip(sorted(expected_keys), predictions, strict=True)
        }

    for min_count in range(1, len(variants) + 1):
        predictions = []
        for row_key in sorted(expected_keys):
            samples = [parsed_by_variant[variant][row_key] for variant in variants]
            objects = aggregate_samples(relation, samples, threshold=None, min_count=min_count)
            predictions.append(prediction_row(metadata[row_key], objects))
        path = args.output_dir / f"consensus_min{min_count}.predictions.jsonl"
        write_jsonl(path, predictions)
        summary = evaluate_matching_predictions(predictions, gold_rows)
        summary_path = args.output_dir / f"consensus_min{min_count}.summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report["consensus"][str(min_count)] = score_record(summary, relation, path)
        policy_name = f"consensus_min{min_count}"
        policy_predictions[policy_name] = {
            row_key: prediction for row_key, prediction in zip(sorted(expected_keys), predictions, strict=True)
        }

    relation_gold = [row for row in gold_rows if row.get("Relation") == relation]
    crossfit_predictions = []
    crossfit_selections = []
    for heldout_key in sorted(expected_keys):
        heldout_subject = heldout_key[1]
        train_gold = [row for row in relation_gold if row.get("SubjectEntity") != heldout_subject]
        candidates = []
        for policy_name, by_key in sorted(policy_predictions.items()):
            train_predictions = [prediction for row_key, prediction in by_key.items() if row_key != heldout_key]
            summary = evaluate_matching_predictions(train_predictions, train_gold)
            score = summary[relation]
            candidates.append(
                (
                    (
                        score["macro-f1"],
                        score["macro-p"],
                        score["macro-r"],
                        -score["avg. #preds"],
                        policy_name,
                    ),
                    policy_name,
                    score,
                )
            )
        _, selected_policy, selected_score = max(candidates)
        crossfit_predictions.append(policy_predictions[selected_policy][heldout_key])
        crossfit_selections.append(
            {
                "heldout_subject": heldout_subject,
                "selected_policy": selected_policy,
                "train_macro_f1": selected_score["macro-f1"],
                "train_macro_precision": selected_score["macro-p"],
                "train_macro_recall": selected_score["macro-r"],
            }
        )

    crossfit_path = args.output_dir / "leave_one_subject_out.predictions.jsonl"
    write_jsonl(crossfit_path, crossfit_predictions)
    crossfit_summary = evaluate_matching_predictions(crossfit_predictions, relation_gold)
    crossfit_summary_path = args.output_dir / "leave_one_subject_out.summary.json"
    crossfit_summary_path.write_text(
        json.dumps(crossfit_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    selection_counts: dict[str, int] = defaultdict(int)
    for selection in crossfit_selections:
        selection_counts[selection["selected_policy"]] += 1
    report["leave_one_subject_out"] = {
        **score_record(crossfit_summary, relation, crossfit_path),
        "selection_rule": "Highest train-fold macro-F1, then precision, recall, fewer predictions, and policy name.",
        "selection_counts": dict(sorted(selection_counts.items())),
        "folds": crossfit_selections,
    }

    report_path = args.output_dir / "source_form_variant_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), **report}, indent=2))


if __name__ == "__main__":
    main()
