#!/usr/bin/env python3
"""Diagnose released-train stock-exchange co-listing priors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260625_latest_area_scale_variant_sweep"
    / "area_scale_0p1_min1_max100_append_cap3.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_stock_train_colisting_prior"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def collect_colisting_rules(train_rows: list[dict[str, Any]]) -> tuple[Counter[tuple[str, str]], Counter[str], dict[str, str]]:
    co_counts: Counter[tuple[str, str]] = Counter()
    src_counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for row in train_rows:
        if row.get("Relation") != "companyTradesAtStockExchange":
            continue
        norms = []
        for obj in canonical_objects(row):
            norm = normalize_string(obj)
            if not norm or norm in norms:
                continue
            norms.append(norm)
            display.setdefault(norm, obj)
        for src in norms:
            src_counts[src] += 1
            for dst in norms:
                if src != dst:
                    co_counts[(src, dst)] += 1
    return co_counts, src_counts, display


def select_rules(
    co_counts: Counter[tuple[str, str]],
    src_counts: Counter[str],
    *,
    min_count: int,
    min_confidence: float,
) -> list[tuple[str, str, int, float]]:
    rules = []
    for (src, dst), count in co_counts.items():
        confidence = count / src_counts[src]
        if count >= min_count and confidence >= min_confidence:
            rules.append((src, dst, count, confidence))
    return sorted(rules, key=lambda item: (-item[2], -item[3], item[0], item[1]))


def apply_rules(
    rows: list[dict[str, Any]],
    rules: list[tuple[str, str, int, float]],
    display: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = deepcopy(rows)
    changes = []
    for row in out:
        if row.get("Relation") != "companyTradesAtStockExchange":
            continue
        old = canonical_objects(row)
        norms = {normalize_string(obj) for obj in old}
        new = old[:]
        added = []
        for src, dst, count, confidence in rules:
            if src in norms and dst not in norms:
                value = display[dst]
                new.append(value)
                norms.add(dst)
                added.append(f"{display[src]}->{value} ({count}, {confidence:.3f})")
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old_count": len(old),
                    "new_count": len(new),
                    "added_rules": "|".join(added),
                    "old": "|".join(old),
                    "new": "|".join(new),
                }
            )
    return out, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-counts", default="1,2,3,4,5")
    parser.add_argument("--min-confidences", default="0,0.25,0.5,0.75,1.0")
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    train_rows = read_jsonl(args.train)
    co_counts, src_counts, display = collect_colisting_rules(train_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rule_inventory = [
        {
            "src": display[src],
            "dst": display[dst],
            "count": count,
            "src_count": src_counts[src],
            "confidence": count / src_counts[src],
        }
        for (src, dst), count in sorted(co_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    write_tsv(
        args.output_dir / "train_colisting_rule_inventory.tsv",
        rule_inventory,
        ["src", "dst", "count", "src_count", "confidence"],
    )

    min_counts = [int(item) for item in args.min_counts.split(",") if item.strip()]
    min_confidences = [float(item) for item in args.min_confidences.split(",") if item.strip()]
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "gold": str(args.gold),
        "train": str(args.train),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_stock_f1": baseline_summary["companyTradesAtStockExchange"]["macro-f1"],
        "baseline_stock_p": baseline_summary["companyTradesAtStockExchange"]["macro-p"],
        "baseline_stock_r": baseline_summary["companyTradesAtStockExchange"]["macro-r"],
        "rule_inventory": str(args.output_dir / "train_colisting_rule_inventory.tsv"),
        "rule_inventory_sha256": sha256(args.output_dir / "train_colisting_rule_inventory.tsv"),
        "runs": [],
    }

    for min_count in min_counts:
        for min_confidence in min_confidences:
            rules = select_rules(
                co_counts,
                src_counts,
                min_count=min_count,
                min_confidence=min_confidence,
            )
            candidate, changes = apply_rules(baseline_rows, rules, display)
            stem = f"stock_colisting_minc{min_count}_conf{str(min_confidence).replace('.', 'p')}"
            output = args.output_dir / f"{stem}.jsonl"
            write_jsonl(output, candidate)
            summary = evaluate_predictions(candidate, gold_rows)
            summary_path = output.with_suffix(".summary.json")
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            changes_path = output.with_suffix(".changes.tsv")
            write_tsv(
                changes_path,
                changes,
                ["SubjectEntity", "old_count", "new_count", "added_rules", "old", "new"],
            )
            report["runs"].append(
                {
                    "name": stem,
                    "min_count": min_count,
                    "min_confidence": min_confidence,
                    "rule_count": len(rules),
                    "changed_rows": len(changes),
                    "output": str(output),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "stock_f1": summary["companyTradesAtStockExchange"]["macro-f1"],
                    "stock_p": summary["companyTradesAtStockExchange"]["macro-p"],
                    "stock_r": summary["companyTradesAtStockExchange"]["macro-r"],
                    "sha256": sha256(output),
                    "sample_rules": [
                        {
                            "src": display[src],
                            "dst": display[dst],
                            "count": count,
                            "confidence": confidence,
                        }
                        for src, dst, count, confidence in rules[:10]
                    ],
                }
            )

    report["runs"].sort(key=lambda row: (row["macro_f1"], row["stock_f1"]), reverse=True)
    report_path = args.output_dir / "stock_train_colisting_prior_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "top": report["runs"][:8]}, indent=2, ensure_ascii=False))
    print(f"Report SHA-256: {sha256(report_path)}")


if __name__ == "__main__":
    main()
