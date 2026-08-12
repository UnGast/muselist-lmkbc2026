#!/usr/bin/env python3
"""Sweep simple per-relation truncation policies for a prediction file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


def parse_relation_counts(raw: str) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue
        relation, counts = item.split("=", 1)
        result[relation] = [int(value) for value in counts.split(",") if value.strip()]
    return result


def apply_limits(rows: list[dict], limits: dict[str, int]) -> list[dict]:
    output = []
    for row in rows:
        new_row = dict(row)
        relation = row["Relation"]
        if relation in limits:
            new_row["ObjectEntities"] = list(row.get("ObjectEntities", []))[: limits[relation]]
        output.append(new_row)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--counts",
        default="awardWonBy=5,10,15,20,30,40,50,60;hasArea=1,2,3,4;hasCapacity=1,2,3,4",
        help="Semicolon-separated RELATION=count,count sweep definition.",
    )
    parser.add_argument("--write-top", type=int, default=5)
    args = parser.parse_args()

    rows = read_jsonl(args.base)
    gold = read_jsonl(args.gold)
    base_summary = evaluate_matching_predictions(rows, gold)
    base_macro = base_summary["*** All Relations ***"]["macro-f1"]
    relation_counts = parse_relation_counts(args.counts)

    variants = []
    for relation, counts in relation_counts.items():
        for count in counts:
            candidate = apply_limits(rows, {relation: count})
            summary = evaluate_matching_predictions(candidate, gold)
            changed = sum(
                1
                for before, after in zip(rows, candidate, strict=True)
                if before.get("ObjectEntities", []) != after.get("ObjectEntities", [])
            )
            variants.append(
                {
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "relation_f1": summary[relation]["macro-f1"],
                    "changed_rows": changed,
                    "limits": {relation: count},
                    "summary": summary,
                    "candidate": candidate,
                }
            )

    # Also sweep all numeric pairs because area/capacity may trade off together.
    area_counts = relation_counts.get("hasArea", [])
    capacity_counts = relation_counts.get("hasCapacity", [])
    for area_count in area_counts:
        for capacity_count in capacity_counts:
            candidate = apply_limits(rows, {"hasArea": area_count, "hasCapacity": capacity_count})
            summary = evaluate_matching_predictions(candidate, gold)
            changed = sum(
                1
                for before, after in zip(rows, candidate, strict=True)
                if before.get("ObjectEntities", []) != after.get("ObjectEntities", [])
            )
            variants.append(
                {
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "relation_f1": None,
                    "changed_rows": changed,
                    "limits": {"hasArea": area_count, "hasCapacity": capacity_count},
                    "summary": summary,
                    "candidate": candidate,
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(variants, key=lambda item: item["macro_f1"], reverse=True)
    report = []
    written = 0
    for index, item in enumerate(ranked, start=1):
        row = {
            "rank": index,
            "macro_f1": item["macro_f1"],
            "changed_rows": item["changed_rows"],
            "limits": item["limits"],
            "relations": {
                relation: item["summary"][relation]["macro-f1"]
                for relation in item["summary"]
                if relation != "*** All Relations ***"
            },
        }
        if item["changed_rows"] and item["macro_f1"] >= base_macro and written < args.write_top:
            stem = "truncate_" + "_".join(f"{relation}_{count}" for relation, count in item["limits"].items())
            output = args.output_dir / f"{stem}.jsonl"
            summary_path = args.output_dir / f"{stem}.summary.json"
            write_jsonl(output, item["candidate"])
            summary_path.write_text(json.dumps(item["summary"], indent=2, ensure_ascii=False) + "\n")
            row["output"] = str(output)
            row["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
            row["summary"] = str(summary_path)
            row["summary_sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            written += 1
        report.append(row)

    report_path = args.output_dir / "truncation_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Base macro-F1: {base_macro:.10f}")
    print("macro_f1 changed limits")
    for item in report[:20]:
        print(f"{item['macro_f1']:.10f} {item['changed_rows']} {item['limits']}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
