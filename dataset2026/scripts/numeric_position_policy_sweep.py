#!/usr/bin/env python3
"""Sweep simple label-free position policies for numeric multi-prediction rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_pairs(values: list[str]) -> list[tuple[str, float]]:
    pairs = []
    for value in values:
        parsed = parse_float(value)
        if parsed is not None:
            pairs.append((value, parsed))
    return pairs


def choose(values: list[str], policy: str) -> list[str]:
    pairs = numeric_pairs(values)
    if len(values) <= 1:
        return values
    if policy == "keep_first":
        return values[:1]
    if policy == "keep_second":
        return values[1:2]
    if policy == "keep_last":
        return values[-1:]
    if policy == "keep_min":
        return [min(pairs, key=lambda item: item[1])[0]] if pairs else values
    if policy == "keep_max":
        return [max(pairs, key=lambda item: item[1])[0]] if pairs else values
    if policy == "drop_ratio_0p8_child":
        if len(pairs) == 2:
            first, second = pairs[0][1], pairs[1][1]
            if first and abs(second / first - 0.8) <= 0.02:
                return [values[0]]
        return values
    if policy == "drop_ratio_0p9_child":
        if len(pairs) == 2:
            first, second = pairs[0][1], pairs[1][1]
            if first and abs(second / first - 0.9) <= 0.02:
                return [values[0]]
        return values
    if policy == "keep_first_for_triple_variants":
        return [values[0]] if len(pairs) == 3 else values
    raise ValueError(policy)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relations", nargs="+", default=["hasArea", "hasCapacity"])
    parser.add_argument(
        "--policies",
        nargs="+",
        default=[
            "keep_first",
            "keep_second",
            "keep_last",
            "keep_min",
            "keep_max",
            "drop_ratio_0p8_child",
            "drop_ratio_0p9_child",
            "keep_first_for_triple_variants",
        ],
    )
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": {
            relation: baseline_summary[relation]["macro-f1"] for relation in args.relations
        },
        "runs": [],
    }

    for relation in args.relations:
        for policy in args.policies:
            rows = deepcopy(baseline_rows)
            changes = []
            for row in rows:
                if row.get("Relation") != relation:
                    continue
                old = canonical_objects(row)
                new = choose(old, policy)
                if new == old:
                    continue
                row["ObjectEntities"] = new
                changes.append(
                    {
                        "SubjectEntity": row["SubjectEntity"],
                        "Relation": relation,
                        "old": old,
                        "new": new,
                    }
                )
            stem = f"{relation}_{policy}"
            candidate_path = args.output_dir / f"{stem}.jsonl"
            summary_path = args.output_dir / f"{stem}.summary.json"
            changes_path = args.output_dir / f"{stem}.changes.json"
            write_jsonl(candidate_path, rows)
            summary = evaluate_predictions(rows, gold_rows)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            report["runs"].append(
                {
                    "relation": relation,
                    "policy": policy,
                    "changed_rows": len(changes),
                    "candidate": str(candidate_path),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "relation_f1": summary[relation]["macro-f1"],
                    "relation_p": summary[relation]["macro-p"],
                    "relation_r": summary[relation]["macro-r"],
                    "sha256": {
                        "candidate": sha256(candidate_path),
                        "summary": sha256(summary_path),
                        "changes": sha256(changes_path),
                    },
                }
            )

    report["runs"].sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)
    report_path = args.output_dir / "numeric_position_policy_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:10]}, indent=2))


if __name__ == "__main__":
    main()
