#!/usr/bin/env python3
"""Rank a Muse capacity candidate pool using independent keep/drop votes."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_capacity_candidate_verifier import parse_vote
from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    pool = [r for r in read_jsonl(args.pool) if r.get("Relation") == "hasCapacity"]
    if args.limit:
        pool = pool[:args.limit]
    votes: dict[tuple[int, int], Counter[str]] = defaultdict(Counter)
    for row in read_jsonl(args.responses):
        votes[(int(row["row_index"]), int(row["candidate_index"]))][parse_vote(row)] += 1

    # All policies were declared before looking at scores. Original order is the
    # deterministic tie-break and candidate zero is the existing final answer.
    policies = {}
    for rule in ("keep_count", "net_keep", "unanimous_keep", "any_keep"):
        rows = []
        audit = []
        for local_index, row in enumerate(pool):
            values = [str(x) for x in row.get("ObjectEntities", [])]
            scored = []
            for candidate_index, value in enumerate(values):
                count = votes.get((local_index, candidate_index), Counter())
                if rule == "keep_count":
                    score = count["keep"]
                elif rule == "net_keep":
                    score = count["keep"] - count["drop"]
                elif rule == "unanimous_keep":
                    score = int(count["keep"] >= 2 and count["drop"] == 0)
                else:
                    score = int(count["keep"] >= 1)
                scored.append((score, -candidate_index, value, dict(count)))
            best = max(scored) if scored else None
            chosen = [best[2]] if best and best[0] > 0 else values[:1]
            rows.append({"SubjectEntity": row["SubjectEntity"], "Relation": "hasCapacity", "ObjectEntities": chosen})
            audit.append({"SubjectEntity": row["SubjectEntity"], "rule": rule, "candidates": scored, "chosen": chosen})
        policies[rule] = (rows, audit)

    baseline = [{"SubjectEntity": r["SubjectEntity"], "Relation": "hasCapacity",
                 "ObjectEntities": [str(x) for x in r.get("ObjectEntities", [])][:1]} for r in pool]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    report = {"purpose": "Released-train-only binary verification ranker over Muse candidates.",
              "pool": str(args.pool), "responses": str(args.responses), "subjects": len(pool), "policies": {}}
    for name, rows, audit in [("baseline_final", baseline, [])] + [(k, *v) for k, v in policies.items()]:
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        if audit:
            write_jsonl(args.output_dir / f"{name}.audit.jsonl", audit)
        score = evaluate_matching_predictions(rows, gold)["hasCapacity"]
        report["policies"][name] = {"macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
                                    "macro_recall": score["macro-r"], "predictions": str(path),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
