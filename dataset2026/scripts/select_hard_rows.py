#!/usr/bin/env python3
"""Select low-scoring validation rows for targeted diagnostic prompt packs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import ROOT, load_official_evaluator, read_jsonl, write_jsonl


def row_key(row: dict) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--relations", default="")
    parser.add_argument("--max-f1", type=float, default=0.0)
    parser.add_argument("--require-gold-nonempty", action="store_true")
    parser.add_argument("--require-pred-empty", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    predictions = read_jsonl(args.predictions)
    gold = read_jsonl(args.gold)
    relations = {item.strip() for item in args.relations.split(",") if item.strip()}

    prediction_by_key = {row_key(row): row for row in predictions}
    gold_by_key = {row_key(row): row for row in gold}
    eval_gold = [row for row in gold if row_key(row) in prediction_by_key]
    eval_predictions = [prediction_by_key[row_key(row)] for row in eval_gold]

    evaluator = load_official_evaluator()
    scores = evaluator.evaluate_per_sr_pair(eval_predictions, eval_gold, evaluator.RELATION_TYPE)
    score_by_key = {row_key(row): row for row in scores}

    selected = []
    report = []
    for gold_row in gold:
        key = row_key(gold_row)
        if key not in prediction_by_key or key not in score_by_key:
            continue
        if relations and gold_row["Relation"] not in relations:
            continue
        pred_objects = prediction_by_key[key].get("ObjectEntities", [])
        gold_objects = gold_row.get("ObjectEntities", [])
        score = score_by_key[key]
        if score["f1"] > args.max_f1:
            continue
        if args.require_gold_nonempty and not gold_objects:
            continue
        if args.require_pred_empty and pred_objects:
            continue
        selected.append(gold_row)
        report.append(
            {
                "SubjectEntity": gold_row["SubjectEntity"],
                "Relation": gold_row["Relation"],
                "f1": score["f1"],
                "p": score["p"],
                "r": score["r"],
                "pred_count": len(pred_objects),
                "gold_count": len(gold_objects),
                "pred": pred_objects,
                "gold": gold_objects,
            }
        )
        if args.limit and len(selected) >= args.limit:
            break

    write_jsonl(args.output, selected)
    report_path = args.report or args.output.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(selected)} rows to {args.output}")
    print(f"Wrote {report_path}")
    print(f"Output SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")
    print(f"Report SHA-256: {hashlib.sha256(report_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
