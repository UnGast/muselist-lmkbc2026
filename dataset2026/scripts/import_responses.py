#!/usr/bin/env python3
"""Import completed batch responses, aggregate, and evaluate."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import (
    NUMERIC_RELATIONS,
    ROOT,
    aggregate_samples,
    evaluate_matching_predictions,
    format_score_table,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    parse_thresholds,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def raw_content(row: dict) -> str:
    for key in ("raw", "content", "response", "completion", "text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    choices = row.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = message.get("content")
        if isinstance(content, str):
            return content
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path, help="JSONL with request metadata and raw/content")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "imported")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--relation-thresholds", default="")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--no-eval", action="store_true", help="Do not evaluate after importing responses")
    args = parser.parse_args()

    rows = read_jsonl(args.responses)
    thresholds = parse_thresholds(args.relation_thresholds)
    if args.threshold is not None:
        thresholds = {relation: args.threshold for relation in thresholds}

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
        raw_row = {
            "request_id": row.get("request_id"),
            "row_index": row["row_index"],
            "sample_index": row["sample_index"],
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
            "raw": raw,
            "parsed": parsed,
        }
        raw_rows.append(raw_row)
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}

    predictions = []
    for key, samples in sorted(grouped.items()):
        relation = meta[key]["Relation"]
        predictions.append(
            prediction_row(meta[key], aggregate_samples(relation, samples, thresholds.get(relation), args.min_count))
        )

    run_name = args.responses.stem
    run_dir = args.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "raw.jsonl", raw_rows)
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    (run_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")
    if not args.no_eval and args.gold.exists():
        summary = evaluate_matching_predictions(predictions, read_jsonl(args.gold))
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {run_dir}")


if __name__ == "__main__":
    main()
