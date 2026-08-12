#!/usr/bin/env python3
"""Evaluate bare city continuations from assistant-prefill death probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import aggregate_samples, evaluate_matching_predictions, read_jsonl, write_jsonl


def city(raw: str) -> list[str]:
    text = raw.strip().strip('`"')
    text = re.split(r'["}\]\n]', text, maxsplit=1)[0].strip()
    text = re.sub(r"^[,:;\s]+|[.,:;\s]+$", "", text)
    return [text] if text and len(text) <= 100 and not any(ch.isdigit() for ch in text) else []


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
        values = city(raw_content(row))
        by_variant[str(row["variant"])][key] = values
        metadata[key] = str(row["SubjectEntity"])
        audit.append({"SubjectEntity": row["SubjectEntity"], "variant": row["variant"],
                      "raw": raw_content(row), "parsed": values, "reasoning": row.get("reasoning", "")})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold = read_jsonl(args.gold)
    variants, keys = sorted(by_variant), sorted(metadata)
    policies = {v: [{"SubjectEntity": metadata[k], "Relation": "personHasCityOfDeath",
                     "ObjectEntities": by_variant[v].get(k, [])} for k in keys] for v in variants}
    for minimum in range(1, len(variants) + 1):
        policies[f"consensus_min{minimum}"] = [
            {"SubjectEntity": metadata[k], "Relation": "personHasCityOfDeath",
             "ObjectEntities": aggregate_samples("personHasCityOfDeath", [by_variant[v].get(k, []) for v in variants],
                                                 threshold=None, min_count=minimum)} for k in keys]
    report = {"purpose": "Released-train assistant-prefill death-city gate", "responses": str(args.responses),
              "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(), "policies": {}}
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        score = evaluate_matching_predictions(rows, gold)["personHasCityOfDeath"]
        report["policies"][name] = {"macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
                                    "macro_recall": score["macro-r"], "empty": score["#empty preds"],
                                    "predictions": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    write_jsonl(args.output_dir / "audit.jsonl", audit)
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
