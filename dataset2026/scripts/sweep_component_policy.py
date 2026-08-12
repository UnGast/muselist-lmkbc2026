#!/usr/bin/env python3
"""Sweep simple policies for applying a partial component prediction file."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def value_key(value: Any, numeric: bool) -> str:
    if numeric:
        parsed = parse_float(value)
        if parsed is not None:
            return f"{parsed:.8g}"
    return normalize_string(str(value))


def dedupe(values: list[str], numeric: bool) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value_key(value, numeric)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def choose(old: list[str], component: list[str], mode: str, numeric: bool) -> list[str]:
    if mode == "replace_covered":
        return component
    if mode == "fallback_empty":
        return component if not old and component else old
    if mode == "fallback_nonempty":
        return component if component else old
    if mode == "union":
        return dedupe(old + component, numeric)
    if mode == "intersection":
        component_keys = {value_key(value, numeric) for value in component}
        return [value for value in old if value_key(value, numeric) in component_keys]
    raise ValueError(mode)


def write_tsv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "Relation", "mode", "old_count", "component_count", "new_count", "old", "component", "new"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--component", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["replace_covered", "fallback_empty", "fallback_nonempty", "union", "intersection"],
    )
    parser.add_argument("--numeric", action="store_true")
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    component_rows = read_jsonl(args.component)
    gold_rows = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    component_by_key = {
        row_key(row): canonical_objects(row)
        for row in component_rows
        if row.get("Relation") == args.relation
    }
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "component": str(args.component),
        "component_sha256": sha256(args.component),
        "gold": str(args.gold),
        "relation": args.relation,
        "numeric": args.numeric,
        "baseline_macro_f1": base_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": base_summary[args.relation]["macro-f1"],
        "runs": [],
    }

    for mode in args.modes:
        candidate = deepcopy(baseline_rows)
        changes = []
        for row in candidate:
            if row.get("Relation") != args.relation:
                continue
            key = row_key(row)
            if key not in component_by_key:
                continue
            old = canonical_objects(row)
            component = component_by_key[key]
            new = choose(old, component, mode, args.numeric)
            if new == old:
                continue
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "mode": mode,
                    "old_count": len(old),
                    "component_count": len(component),
                    "new_count": len(new),
                    "old": "|".join(old),
                    "component": "|".join(component),
                    "new": "|".join(new),
                }
            )

        stem = f"{args.relation}_{mode}"
        candidate_path = args.output_dir / f"{stem}.jsonl"
        summary_path = args.output_dir / f"{stem}.summary.json"
        changes_path = args.output_dir / f"{stem}.changes.tsv"
        write_jsonl(candidate_path, candidate)
        write_tsv(changes_path, changes)
        summary = evaluate_predictions(candidate, gold_rows)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        report["runs"].append(
            {
                "mode": mode,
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

    report["runs"].sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)
    report_path = args.output_dir / "component_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:5]}, indent=2))


if __name__ == "__main__":
    main()
