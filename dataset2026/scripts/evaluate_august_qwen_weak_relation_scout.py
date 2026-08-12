#!/usr/bin/env python3
"""Evaluate each fixed prompt variant from the August Qwen train scout."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    NUMERIC_RELATIONS,
    evaluate_matching_predictions,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parsed_objects(row: dict[str, Any]) -> list[str]:
    raw = raw_content(row)
    parsed = parse_object_list(raw)
    if row["Relation"] in NUMERIC_RELATIONS and not any(
        parse_float(value) is not None for value in parsed
    ):
        parsed = parse_numeric_candidates(raw)
    return [str(value) for value in parsed]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    errors = []
    for row in read_jsonl(args.responses):
        if row.get("error"):
            errors.append({"request_id": row.get("request_id"), "error": row["error"]})
        grouped[row["variant"]].append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "ObjectEntities": parsed_objects(row),
            }
        )

    gold = read_jsonl(args.gold)
    results = []
    for variant, predictions in sorted(grouped.items()):
        prediction_path = args.output_dir / f"{variant}.predictions.jsonl"
        write_jsonl(prediction_path, predictions)
        summary = evaluate_matching_predictions(predictions, gold)
        relation = predictions[0]["Relation"]
        score = summary[relation]
        results.append(
            {
                "variant": variant,
                "relation": relation,
                "rows": len(predictions),
                "macro_f1": score["macro-f1"],
                "macro_precision": score["macro-p"],
                "macro_recall": score["macro-r"],
                "empty_predictions": score["#empty preds"],
                "predictions": str(prediction_path),
                "predictions_sha256": sha256(prediction_path),
            }
        )

    results.sort(key=lambda item: (item["relation"], -item["macro_f1"], item["variant"]))
    report = {
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "gold_sha256": sha256(args.gold),
        "response_rows": sum(len(rows) for rows in grouped.values()),
        "errors": errors,
        "results": results,
    }
    report_path = args.output_dir / "scout_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
