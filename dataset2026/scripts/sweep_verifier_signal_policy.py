#!/usr/bin/env python3
"""Sweep fixed keep/drop policies for verifier true/false signals."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from apply_verification import parse_valid, response_content
from lmkbc_utils import canonical_objects, evaluate_predictions, prediction_row, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def write_changes(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "Relation", "policy", "old_count", "new_count", "old", "new", "true_values", "false_values"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def apply_policy(objects: list[str], true_values: set[str], false_values: set[str], policy: str) -> list[str]:
    if policy == "keep_true":
        return [obj for obj in objects if obj in true_values]
    if policy == "drop_true":
        return [obj for obj in objects if obj not in true_values]
    if policy == "drop_false":
        return [obj for obj in objects if obj not in false_values]
    if policy == "keep_unverified_or_true":
        return [obj for obj in objects if obj not in false_values or obj in true_values]
    raise ValueError(policy)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    args = parser.parse_args()

    verdicts: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    for row in read_jsonl(args.responses):
        if row["Relation"] != args.relation:
            continue
        verdicts[key(row)][str(row["candidate"])] = parse_valid(response_content(row))

    rows0 = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    base_summary = evaluate_predictions(rows0, gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "relation": args.relation,
        "baseline_macro_f1": base_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": base_summary[args.relation]["macro-f1"],
        "policies": [],
    }
    for policy in ["keep_true", "drop_true", "drop_false", "keep_unverified_or_true"]:
        out_rows = []
        changes = []
        for row in rows0:
            if row["Relation"] != args.relation:
                out_rows.append(row)
                continue
            objects = canonical_objects(row)
            row_verdicts = verdicts.get(key(row), {})
            true_values = {value for value, valid in row_verdicts.items() if valid}
            false_values = {value for value, valid in row_verdicts.items() if not valid}
            new = apply_policy(objects, true_values, false_values, policy)
            out_rows.append(prediction_row(row, new))
            if new != objects:
                changes.append(
                    {
                        "SubjectEntity": row["SubjectEntity"],
                        "Relation": row["Relation"],
                        "policy": policy,
                        "old_count": len(objects),
                        "new_count": len(new),
                        "old": "|".join(objects),
                        "new": "|".join(new),
                        "true_values": "|".join(sorted(true_values)),
                        "false_values": "|".join(sorted(false_values)),
                    }
                )
        candidate_path = args.output_dir / f"{args.relation}_{policy}.jsonl"
        summary_path = args.output_dir / f"{args.relation}_{policy}.summary.json"
        changes_path = args.output_dir / f"{args.relation}_{policy}.changes.tsv"
        write_jsonl(candidate_path, out_rows)
        write_changes(changes_path, changes)
        summary = evaluate_predictions(out_rows, gold)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        report["policies"].append(
            {
                "policy": policy,
                "changed_rows": len(changes),
                "candidate": str(candidate_path),
                "summary": str(summary_path),
                "changes": str(changes_path),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "relation_f1": summary[args.relation]["macro-f1"],
                "relation_p": summary[args.relation]["macro-p"],
                "relation_r": summary[args.relation]["macro-r"],
                "sha256": {
                    "candidate": sha256(candidate_path),
                    "summary": sha256(summary_path),
                    "changes": sha256(changes_path),
                },
            }
        )

    report["policies"].sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)
    report_path = args.output_dir / "verifier_signal_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["policies"]}, indent=2))


if __name__ == "__main__":
    main()
