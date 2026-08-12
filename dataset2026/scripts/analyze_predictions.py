#!/usr/bin/env python3
"""Print compact diagnostics for an LM-KBC prediction file."""

from __future__ import annotations

import argparse
import importlib.util
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import ROOT, evaluate_matching_predictions, evaluate_predictions, format_score_table, read_jsonl


def official_eval():
    spec = importlib.util.spec_from_file_location("official_evaluate", ROOT / "evaluate.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load evaluator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--full-gold", action="store_true", help="Score against the full gold file instead of matching rows")
    args = parser.parse_args()

    preds = read_jsonl(args.predictions)
    gold = read_jsonl(args.gold)
    if args.full_gold:
        eval_gold = gold
        summary = evaluate_predictions(preds, eval_gold)
    else:
        keys = {(row["SubjectEntity"], row["Relation"]) for row in preds}
        eval_gold = [row for row in gold if (row["SubjectEntity"], row["Relation"]) in keys]
        summary = evaluate_matching_predictions(preds, gold)
    print(format_score_table(summary))

    ev = official_eval()
    scores = ev.evaluate_per_sr_pair(preds, eval_gold, ev.RELATION_TYPE)
    by_relation = defaultdict(list)
    for score in scores:
        by_relation[score["Relation"]].append(score)

    print("\nLowest-F1 rows per relation")
    print("===========================")
    pred_dict = {(row["SubjectEntity"], row["Relation"]): row.get("ObjectEntities", []) for row in preds}
    gold_dict = {(row["SubjectEntity"], row["Relation"]): row.get("ObjectEntities", []) for row in eval_gold}
    for relation in sorted(by_relation):
        print(f"\n{relation}")
        rows = sorted(by_relation[relation], key=lambda row: (row["f1"], row["SubjectEntity"]))[: args.limit]
        for row in rows:
            key = (row["SubjectEntity"], relation)
            print(
                f"  f1={row['f1']:.3f} p={row['p']:.3f} r={row['r']:.3f} "
                f"subject={row['SubjectEntity']!r} pred={pred_dict.get(key, [])!r} gold={gold_dict.get(key, [])!r}"
            )


if __name__ == "__main__":
    main()
