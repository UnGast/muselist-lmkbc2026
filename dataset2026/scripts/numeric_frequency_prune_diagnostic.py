#!/usr/bin/env python3
"""Diagnose pruning repeated numeric predictions by within-candidate frequency."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from lmkbc_utils import evaluate_predictions, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", default="2,3,4,5,6,8,10,12,15,20")
    args = parser.parse_args()

    rows0 = read_jsonl(args.input)
    gold = read_jsonl(args.gold)
    thresholds = [int(value) for value in args.thresholds.split(",") if value.strip()]
    relation_sets = [
        ("hasCapacity",),
        ("hasArea",),
        ("hasCapacity", "hasArea"),
    ]

    results = []
    for rels in relation_sets:
        for threshold in thresholds:
            for keep_sole in [False, True]:
                counts: Counter[str] = Counter()
                for row in rows0:
                    if row["Relation"] in rels:
                        for obj in row.get("ObjectEntities", []):
                            counts[str(obj)] += 1
                banned = {value for value, count in counts.items() if count >= threshold}
                rows = copy.deepcopy(rows0)
                changed_rows = 0
                dropped_values = 0
                for row in rows:
                    if row["Relation"] not in rels:
                        continue
                    old = [str(obj) for obj in row.get("ObjectEntities", [])]
                    if keep_sole and len(old) == 1:
                        continue
                    new = [obj for obj in old if obj not in banned]
                    if new != old:
                        row["ObjectEntities"] = new
                        changed_rows += 1
                        dropped_values += len(old) - len(new)

                summary = evaluate_predictions(rows, gold)
                results.append(
                    {
                        "relations": list(rels),
                        "threshold": threshold,
                        "keep_sole": keep_sole,
                        "banned_values": sorted(banned),
                        "changed_rows": changed_rows,
                        "dropped_values": dropped_values,
                        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                        "hasCapacity_f1": summary["hasCapacity"]["macro-f1"],
                        "hasArea_f1": summary["hasArea"]["macro-f1"],
                    }
                )

    best = max(results, key=lambda row: row["macro_f1"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "input": str(args.input),
                "gold": str(args.gold),
                "hypothesis": "Repeated numeric predictions are generic guesses that can be pruned using only within-candidate frequency.",
                "best": best,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print(json.dumps(best, indent=2, ensure_ascii=False))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
