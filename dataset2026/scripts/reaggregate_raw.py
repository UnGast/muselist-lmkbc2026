#!/usr/bin/env python3
"""Re-aggregate saved raw model generations with new thresholds."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import aggregate_samples, evaluate_matching_predictions, format_score_table, parse_thresholds, prediction_row, read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_jsonl", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--relation-thresholds", default="")
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    thresholds = parse_thresholds(args.relation_thresholds)
    if args.threshold is not None:
        thresholds = {relation: args.threshold for relation in thresholds}

    raw_rows = read_jsonl(args.raw_jsonl)
    grouped = defaultdict(list)
    row_meta = {}
    for row in raw_rows:
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[key].append(row.get("parsed", []))
        row_meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}

    predictions = []
    for key in sorted(grouped):
        meta = row_meta[key]
        predictions.append(
            prediction_row(
                meta,
                aggregate_samples(meta["Relation"], grouped[key], thresholds.get(meta["Relation"]), args.min_count),
            )
        )

    suffix = f"t{args.threshold:.2f}" if args.threshold is not None else "relation_thresholds"
    output = args.output or args.raw_jsonl.parent / f"predictions.{suffix}.jsonl"
    write_jsonl(output, predictions)
    summary = evaluate_matching_predictions(predictions, read_jsonl(args.gold))
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(format_score_table(summary))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
