#!/usr/bin/env python3
"""Filter only candidates covered by verifier responses."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from apply_verification import parse_valid, response_content
from lmkbc_utils import evaluate_matching_predictions, format_score_table, prediction_row, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("verification_responses", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    verdicts = defaultdict(dict)
    for row in read_jsonl(args.verification_responses):
        key = (row["SubjectEntity"], row["Relation"])
        verdicts[key][row["candidate"]] = parse_valid(response_content(row))

    filtered = []
    for row in read_jsonl(args.predictions):
        key = (row["SubjectEntity"], row["Relation"])
        objects = row.get("ObjectEntities", [])
        if key in verdicts:
            row_verdicts = verdicts[key]
            objects = [obj for obj in objects if obj not in row_verdicts or row_verdicts[obj]]
        filtered.append(prediction_row(row, [str(obj) for obj in objects]))

    write_jsonl(args.output, filtered)
    if args.gold.exists():
        summary = evaluate_matching_predictions(filtered, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(format_score_table(summary))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
