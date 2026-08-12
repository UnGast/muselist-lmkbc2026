#!/usr/bin/env python3
"""Evaluate first-number continuations from assistant-prefill capacity probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import aggregate_samples, evaluate_matching_predictions, parse_numeric_candidates, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    by_variant = defaultdict(dict)
    metadata = {}
    audit = []
    for row in read_jsonl(args.responses):
        key = (int(row["row_index"]), str(row["SubjectEntity"]))
        raw = raw_content(row)
        values = parse_numeric_candidates(raw)[:1]
        by_variant[str(row["variant"])][key] = values
        metadata[key] = str(row["SubjectEntity"])
        audit.append({"SubjectEntity": row["SubjectEntity"], "variant": row["variant"], "raw": raw,
                      "reasoning": row.get("reasoning", ""), "parsed": values, "error": row.get("error")})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    report = {"purpose": "Released-train assistant-prefill capacity gate", "responses": str(args.responses),
              "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(), "policies": {}}
    variants = sorted(by_variant)
    keys = sorted(metadata)
    policies = {variant: [{"SubjectEntity": metadata[key], "Relation": "hasCapacity",
                           "ObjectEntities": by_variant[variant].get(key, [])} for key in keys] for variant in variants}
    for minimum in range(1, len(variants) + 1):
        policies[f"consensus_min{minimum}"] = [
            {"SubjectEntity": metadata[key], "Relation": "hasCapacity",
             "ObjectEntities": aggregate_samples("hasCapacity", [by_variant[v].get(key, []) for v in variants],
                                                 threshold=None, min_count=minimum)} for key in keys]
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        score = evaluate_matching_predictions(rows, gold)["hasCapacity"]
        report["policies"][name] = {"macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
                                    "macro_recall": score["macro-r"], "empty": score["#empty preds"],
                                    "predictions": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    write_jsonl(args.output_dir / "audit.jsonl", audit)
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
