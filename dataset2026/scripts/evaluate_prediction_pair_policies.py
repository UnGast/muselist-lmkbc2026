#!/usr/bin/env python3
"""Evaluate fixed base/alternate prediction combinations on matching keys."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl


def union(left: list[str], right: list[str]) -> list[str]:
    seen = set()
    output = []
    for value in left + right:
        key = normalize_string(str(value))
        if key and key not in seen:
            seen.add(key)
            output.append(str(value))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--alternate", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    key = lambda row: (str(row["SubjectEntity"]), str(row["Relation"]))
    base = {key(row): row for row in read_jsonl(args.base) if row.get("Relation") == args.relation}
    alternate = {key(row): row for row in read_jsonl(args.alternate) if row.get("Relation") == args.relation}
    keys = sorted(set(base) & set(alternate))
    if not keys:
        raise SystemExit("No matching keys")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policies = {name: [] for name in ("base", "alternate", "replace_nonempty", "fallback_on_base_empty", "union", "intersection")}
    for item in keys:
        left = [str(value) for value in base[item].get("ObjectEntities", [])]
        right = [str(value) for value in alternate[item].get("ObjectEntities", [])]
        common = {normalize_string(value) for value in right}
        values = {
            "base": left,
            "alternate": right,
            "replace_nonempty": right if right else left,
            "fallback_on_base_empty": left if left else right,
            "union": union(left, right),
            "intersection": [value for value in left if normalize_string(value) in common],
        }
        for name, objects in values.items():
            policies[name].append({"SubjectEntity": item[0], "Relation": item[1], "ObjectEntities": objects})

    gold = read_jsonl(args.gold)
    report = {"base": str(args.base), "alternate": str(args.alternate), "relation": args.relation,
              "matching_keys": len(keys), "policies": {}}
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        score = evaluate_matching_predictions(rows, gold)[args.relation]
        report["policies"][name] = {
            "macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
            "macro_recall": score["macro-r"], "avg_predictions": score["avg. #preds"],
            "empty_predictions": score["#empty preds"], "predictions": str(path),
            "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    report_path = args.output_dir / "prediction_pair_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
