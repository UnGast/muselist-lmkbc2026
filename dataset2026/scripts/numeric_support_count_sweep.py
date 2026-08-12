#!/usr/bin/env python3
"""Sweep numeric pruning policies using total support in saved response files."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


def parse_label_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected LABEL=PATH")
    label, path = value.split("=", 1)
    return label, Path(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_values(raw: object) -> list[float]:
    values: list[float] = []
    for item in parse_object_list(raw):
        value = parse_float(item)
        if value is not None:
            values.append(value)
    if not values:
        for item in parse_numeric_candidates(raw):
            value = parse_float(item)
            if value is not None:
                values.append(value)
    return [value for value in values if 0 < value <= 1_000_000_000]


def near(left: float, right: float, tolerance: float) -> bool:
    if right == 0:
        return False
    return abs(left - right) / abs(right) <= tolerance or abs(left - right) / max(abs(left), 1) <= tolerance


def source_values(sources: list[tuple[str, Path]], relation: str) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for label, path in sources:
        for row in read_jsonl(path):
            if row.get("Relation") != relation:
                continue
            out[row["SubjectEntity"]][label].extend(numeric_values(row.get("raw", "")))
    return out


def apply_policy(
    rows0: list[dict[str, Any]],
    relation: str,
    values_by_subject: dict[str, dict[str, list[float]]],
    *,
    tolerance: float,
    min_sources: int,
    min_total: int,
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(rows0)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("Relation") != relation:
            continue
        old = canonical_objects(row)
        kept: list[str] = []
        for item in old:
            value = parse_float(item)
            if value is None:
                continue
            source_hits = 0
            total_hits = 0
            for values in values_by_subject.get(row["SubjectEntity"], {}).values():
                hits = sum(1 for other in values if near(value, other, tolerance))
                if hits:
                    source_hits += 1
                    total_hits += hits
            if source_hits >= min_sources and total_hits >= min_total:
                kept.append(item)
        if mode == "fallback_original" and not kept:
            kept = old
        if kept != old:
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "old": old,
                    "new": kept,
                    "tolerance": tolerance,
                    "min_sources": min_sources,
                    "min_total": min_total,
                    "mode": mode,
                }
            )
            row["ObjectEntities"] = kept
    return rows, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--source", type=parse_label_path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.33, 0.5, 0.75, 1.0])
    parser.add_argument("--min-sources", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--min-total-max", type=int, default=15)
    parser.add_argument("--modes", nargs="+", default=["fallback_original", "keep_empty"])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    baseline_summary = evaluate_predictions(rows, gold)
    values_by_subject = source_values(args.source, args.relation)

    best: dict[str, Any] | None = None
    policies: list[dict[str, Any]] = []
    for tolerance in args.tolerances:
        for min_sources in args.min_sources:
            for min_total in range(1, args.min_total_max + 1):
                for mode in args.modes:
                    candidate, changes = apply_policy(
                        rows,
                        args.relation,
                        values_by_subject,
                        tolerance=tolerance,
                        min_sources=min_sources,
                        min_total=min_total,
                        mode=mode,
                    )
                    summary = evaluate_predictions(candidate, gold)
                    policy = {
                        "tolerance": tolerance,
                        "min_sources": min_sources,
                        "min_total": min_total,
                        "mode": mode,
                        "changed_rows": len(changes),
                        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                        "relation_f1": summary[args.relation]["macro-f1"],
                        "relation_p": summary[args.relation]["macro-p"],
                        "relation_r": summary[args.relation]["macro-r"],
                    }
                    policies.append(policy)
                    if best is None or (policy["macro_f1"], policy["relation_f1"], -len(changes)) > (
                        best["policy"]["macro_f1"],
                        best["policy"]["relation_f1"],
                        -len(best["changes"]),
                    ):
                        best = {"policy": policy, "candidate": candidate, "changes": changes, "summary": summary}

    assert best is not None
    policy = best["policy"]
    stem = (
        f"best_{args.relation}_tol{str(policy['tolerance']).replace('.', 'p')}"
        f"_src{policy['min_sources']}_total{policy['min_total']}_{policy['mode']}"
    )
    prediction_path = args.output_dir / f"{stem}.jsonl"
    summary_path = args.output_dir / f"{stem}.summary.json"
    changes_path = args.output_dir / f"{stem}.changes.json"
    write_jsonl(prediction_path, best["candidate"])
    summary_path.write_text(json.dumps(best["summary"], indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    changes_path.write_text(json.dumps(best["changes"], indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "relation": args.relation,
        "sources": [{"label": label, "path": str(path), "sha256": sha256(path)} for label, path in args.source],
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": baseline_summary[args.relation]["macro-f1"],
        "policies": sorted(policies, key=lambda item: (item["macro_f1"], item["relation_f1"], -item["changed_rows"]), reverse=True),
        "best_output": str(prediction_path),
        "best_output_sha256": sha256(prediction_path),
        "best_summary": str(summary_path),
        "best_summary_sha256": sha256(summary_path),
        "best_changes": str(changes_path),
        "best_changes_sha256": sha256(changes_path),
    }
    report_path = args.output_dir / f"{args.relation}_support_count_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "report_sha256": sha256(report_path),
                "best": report["policies"][0],
                "best_output": str(prediction_path),
                "best_output_sha256": report["best_output_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
