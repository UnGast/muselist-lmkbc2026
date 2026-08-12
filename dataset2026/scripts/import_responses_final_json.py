#!/usr/bin/env python3
"""Import responses by parsing only the final JSON answer segment.

Some reasoning endpoints emit text like ``<think>...</think>`` followed by the
actual JSON answer. The standard permissive importer is useful for terse models,
but for these outputs it can accidentally mine entities from the reasoning text.
This importer intentionally parses only the text after the final ``</think>``
tag, falling back to the last JSON-looking ``{"ObjectEntities": ...}`` segment.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    NUMERIC_RELATIONS,
    ROOT,
    aggregate_samples,
    evaluate_matching_predictions,
    format_score_table,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def raw_content(row: dict[str, Any]) -> str:
    for key in ("raw", "content", "response", "completion", "text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    choices = row.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        message = first.get("message", {}) if isinstance(first, dict) else {}
        content = message.get("content")
        if isinstance(content, str):
            return content
    return ""


def final_answer_segment(raw: str) -> str:
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    marker = '{"ObjectEntities"'
    if marker in raw:
        return raw[raw.rfind(marker) :].strip()
    return raw.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "imported_final_json")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()

    raw_rows = []
    grouped: dict[tuple[int, str, str], list[list[str]]] = defaultdict(list)
    meta: dict[tuple[int, str, str], dict[str, str]] = {}

    for row in read_jsonl(args.responses):
        raw = raw_content(row)
        segment = final_answer_segment(raw)
        parsed = parse_object_list(segment)
        if row["Relation"] in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in parsed):
            parsed = parse_numeric_candidates(segment)
        raw_rows.append(
            {
                "request_id": row.get("request_id"),
                "row_index": row["row_index"],
                "sample_index": row["sample_index"],
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "raw": raw,
                "final_segment": segment,
                "parsed": parsed,
            }
        )
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}

    predictions = []
    for key, samples in sorted(grouped.items()):
        relation = meta[key]["Relation"]
        predictions.append(prediction_row(meta[key], aggregate_samples(relation, samples, None, args.min_count)))

    run_dir = args.output_dir / args.responses.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "raw.jsonl", raw_rows)
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    if not args.no_eval and args.gold.exists():
        summary = evaluate_matching_predictions(predictions, read_jsonl(args.gold))
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {run_dir}")


if __name__ == "__main__":
    main()
