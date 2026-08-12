#!/usr/bin/env python3
"""Train-gate deterministic prefix caps for ordered award candidate lists."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--caps", type=int, nargs="+", default=[10, 20, 30, 40, 50, 60, 70, 80, 100, 120])
    args = parser.parse_args()
    rows = [r for r in read_jsonl(args.predictions) if r.get("Relation") == "awardWonBy"]
    gold = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"predictions": str(args.predictions), "gold": str(args.gold), "policies": {}}
    policies = {}
    for cap in [0] + sorted(set(args.caps)):
        candidate = [{"SubjectEntity": r["SubjectEntity"], "Relation": r["Relation"],
                      "ObjectEntities": list(r.get("ObjectEntities", [])) if cap == 0 else list(r.get("ObjectEntities", []))[:cap]}
                     for r in rows]
        policies[cap] = candidate
        path = args.output_dir / f"prefix_cap_{cap or 'none'}.predictions.jsonl"
        write_jsonl(path, candidate)
        score = evaluate_matching_predictions(candidate, gold)["awardWonBy"]
        report["policies"][str(cap)] = {"macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
            "macro_recall": score["macro-r"], "avg_predictions": score["avg. #preds"], "predictions": str(path),
            "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    selected = []
    folds = []
    for heldout in rows:
        subject = str(heldout["SubjectEntity"])
        fold_gold = [r for r in gold if r.get("Relation") != "awardWonBy" or str(r.get("SubjectEntity")) != subject]
        ranked = []
        for cap, candidate in policies.items():
            fold_rows = [r for r in candidate if str(r["SubjectEntity"]) != subject]
            score = evaluate_matching_predictions(fold_rows, fold_gold)["awardWonBy"]
            ranked.append((score["macro-f1"], score["macro-p"], score["macro-r"], -cap if cap else -10000, cap))
        chosen = max(ranked)[-1]
        selected.append(next(r for r in policies[chosen] if str(r["SubjectEntity"]) == subject))
        folds.append({"heldout_subject": subject, "selected_cap": chosen})
    selected_path = args.output_dir / "leave_one_award_out.predictions.jsonl"
    write_jsonl(selected_path, selected)
    score = evaluate_matching_predictions(selected, gold)["awardWonBy"]
    report["leave_one_award_out"] = {"macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
        "macro_recall": score["macro-r"], "predictions": str(selected_path), "folds": folds}
    path = args.output_dir / "award_prefix_cap_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(path), **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
