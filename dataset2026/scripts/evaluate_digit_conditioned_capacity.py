#!/usr/bin/env python3
"""Evaluate disjoint leading-digit capacity branches without median aggregation."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions, parse_float, parse_object_list, prediction_row, read_jsonl, write_jsonl


ALLOWED = {
    "digits_12": {"1", "2"},
    "digits_34": {"3", "4"},
    "digits_56": {"5", "6"},
    "digits_789": {"7", "8", "9"},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_values(row: dict) -> list[str]:
    result = []
    for value in parse_object_list(raw_content(row)):
        parsed = parse_float(value)
        if parsed is None or parsed <= 0:
            continue
        result.append(str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else str(parsed))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    grouped = defaultdict(list)
    meta = {}
    invalid = []
    for row in read_jsonl(args.responses):
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        bucket = row["digit_bucket"]
        values = normalized_values(row)
        valid = [value for value in values if value.lstrip("0")[:1] in ALLOWED[bucket]]
        if values != valid:
            invalid.append({"request_id": row["request_id"], "bucket": bucket, "values": values})
        grouped[key].append((bucket, valid))
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}

    policies = {"branch_union": [], "single_firing_branch": [], "first_firing_branch": []}
    pool_rows = []
    for key in sorted(grouped):
        branch_values = []
        firing = []
        for bucket, values in grouped[key]:
            if values:
                firing.append((bucket, values))
            for value in values:
                if value not in branch_values:
                    branch_values.append(value)
        single = firing[0][1] if len(firing) == 1 else []
        first = firing[0][1] if firing else []
        policies["branch_union"].append(prediction_row(meta[key], branch_values))
        policies["single_firing_branch"].append(prediction_row(meta[key], single))
        policies["first_firing_branch"].append(prediction_row(meta[key], first))
        pool_rows.append({**meta[key], "ObjectEntities": branch_values, "firing_branches": [bucket for bucket, _ in firing]})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    report = {
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "subjects": len(grouped),
        "invalid_branch_outputs": invalid,
        "policies": {},
    }
    for name, predictions in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, predictions)
        summary = evaluate_matching_predictions(predictions, gold)
        score = summary["hasCapacity"]
        report["policies"][name] = {
            "macro_f1": score["macro-f1"],
            "macro_precision": score["macro-p"],
            "macro_recall": score["macro-r"],
            "avg_predictions": score["avg. #preds"],
            "empty_predictions": score["#empty preds"],
            "predictions": str(path),
            "predictions_sha256": sha256(path),
        }
    pool_path = args.output_dir / "branch_pool.jsonl"
    write_jsonl(pool_path, pool_rows)
    report["branch_pool"] = str(pool_path)
    report["branch_pool_sha256"] = sha256(pool_path)
    report_path = args.output_dir / "digit_conditioned_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
