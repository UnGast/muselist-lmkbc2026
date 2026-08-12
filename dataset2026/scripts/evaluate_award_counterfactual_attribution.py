#!/usr/bin/env python3
"""Evaluate conservative and strict policies from counterfactual attributions."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


def parsed_json(text: str) -> dict:
    try:
        value = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return {}
        try:
            value = json.loads(match.group())
        except Exception:
            return {}
    return value.get("Attributions", {}) if isinstance(value, dict) else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    policies = {"base": [], "conservative_drop_other": [], "strict_target_only": []}
    audit = {"attributed_target": 0, "attributed_other": 0, "none_or_unknown": 0, "missing": 0}
    for row in read_jsonl(args.responses):
        candidates = [str(v) for v in row.get("candidate_values", [])]
        awards = [str(v) for v in row.get("award_ids", [])]
        target_id = f"A{awards.index(str(row['SubjectEntity'])) + 1}"
        attrs = parsed_json(raw_content(row))
        conservative, strict = [], []
        for index, candidate in enumerate(candidates, 1):
            label = str(attrs.get(f"C{index}", "")).upper().strip()
            if label == target_id:
                audit["attributed_target"] += 1; conservative.append(candidate); strict.append(candidate)
            elif re.fullmatch(r"A\d+", label) and label != target_id:
                audit["attributed_other"] += 1
            else:
                audit["none_or_unknown" if label in {"NONE", "UNKNOWN"} else "missing"] += 1
                conservative.append(candidate)
        base = {"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy", "ObjectEntities": candidates}
        policies["base"].append(base)
        policies["conservative_drop_other"].append({**base, "ObjectEntities": conservative})
        policies["strict_target_only"].append({**base, "ObjectEntities": strict})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    report = {"responses": str(args.responses), "audit": audit, "policies": {}}
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"; write_jsonl(path, rows)
        score = evaluate_matching_predictions(rows, gold)["awardWonBy"]
        report["policies"][name] = {"macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
            "macro_recall": score["macro-r"], "avg_predictions": score["avg. #preds"],
            "predictions": str(path), "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path = args.output_dir / "counterfactual_attribution_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(path), **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
