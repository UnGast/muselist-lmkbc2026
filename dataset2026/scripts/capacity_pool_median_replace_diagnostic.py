#!/usr/bin/env python3
"""Replace rank-1 capacity values using a train-derived median choice.

This diagnostic starts from a baseline prediction file and a separate
hasCapacity candidate pool. It only changes a row when released-train venue
medians confidently prefer one candidate from the pool; otherwise it preserves
the original baseline row. It does not invent capacity values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from capacity_train_median_pair_choice_diagnostic import candidate_numbers, choose_existing, row_medians
from capacity_train_priors import build_medians
from lmkbc_utils import canonical_objects, evaluate_predictions, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def score_macro(summary: dict[str, dict[str, float]]) -> float:
    return summary["*** All Relations ***"]["macro-f1"]


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    pool_by_key: dict[tuple[str, str], dict[str, Any]],
    medians: dict[tuple[str, str], float],
    *,
    mode: str,
    margin: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    for row in baseline_rows:
        new_row = dict(row)
        if row.get("Relation") != "hasCapacity":
            out.append(new_row)
            continue

        pool_row = pool_by_key.get(row_key(row))
        if not pool_row:
            out.append(new_row)
            continue
        values = candidate_numbers(pool_row)
        medians_for_row = row_medians(row["SubjectEntity"], medians, mode)
        if len(values) < 2 or not medians_for_row:
            out.append(new_row)
            continue

        chosen, meta = choose_existing(values, medians_for_row, margin)
        before = canonical_objects(row)
        if chosen is not None and [chosen] != before:
            new_row["ObjectEntities"] = [chosen]
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "before": before,
                    "after": [chosen],
                    "pool": canonical_objects(pool_row),
                    "row_medians": [{"key": list(key), "median": value} for key, value in medians_for_row],
                    **meta,
                }
            )
        out.append(new_row)
    return out, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-group-sizes", default="2,3,4,5,8,10,15,20")
    parser.add_argument("--modes", default="first_key,median_of_keys,all_keys_best")
    parser.add_argument("--margins", default="0,0.05,0.1,0.2,0.33,0.5,0.75,1.0")
    parser.add_argument("--write-nonnegative", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    pool_rows = read_jsonl(args.pool)
    train_rows = read_jsonl(args.train)
    gold_rows = read_jsonl(args.gold)
    pool_by_key = {row_key(row): row for row in pool_rows if row.get("Relation") == "hasCapacity"}
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    base_macro = score_macro(base_summary)

    report: dict[str, Any] = {
        "experiment": "capacity_pool_median_replace_diagnostic",
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "pool": str(args.pool),
        "pool_sha256": sha256(args.pool),
        "train": str(args.train),
        "gold": str(args.gold),
        "baseline_macro_f1": base_macro,
        "baseline_capacity": base_summary["hasCapacity"],
        "runs": [],
    }

    min_group_sizes = [int(item) for item in args.min_group_sizes.split(",") if item.strip()]
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    margins = [float(item) for item in args.margins.split(",") if item.strip()]
    for min_group_size in min_group_sizes:
        medians = build_medians(train_rows, min_group_size)
        for mode in modes:
            for margin in margins:
                candidate, changes = apply_policy(
                    baseline_rows,
                    pool_by_key,
                    medians,
                    mode=mode,
                    margin=margin,
                )
                summary = evaluate_predictions(candidate, gold_rows)
                stem = f"capacity_pool_median_replace_mg{min_group_size}_{mode}_margin{margin:g}".replace(".", "p")
                row = {
                    "min_group_size": min_group_size,
                    "mode": mode,
                    "margin": margin,
                    "changed_rows": len(changes),
                    "macro_f1": score_macro(summary),
                    "capacity_f1": summary["hasCapacity"]["macro-f1"],
                    "capacity_p": summary["hasCapacity"]["macro-p"],
                    "capacity_r": summary["hasCapacity"]["macro-r"],
                }
                if changes and (not args.write_nonnegative or row["macro_f1"] >= base_macro):
                    output = args.output_dir / f"{stem}.jsonl"
                    changes_path = args.output_dir / f"{stem}.changes.json"
                    summary_path = args.output_dir / f"{stem}.summary.json"
                    write_jsonl(output, candidate)
                    changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
                    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
                    row.update(
                        {
                            "output": str(output),
                            "output_sha256": sha256(output),
                            "changes": str(changes_path),
                            "changes_sha256": sha256(changes_path),
                            "summary": str(summary_path),
                            "summary_sha256": sha256(summary_path),
                        }
                    )
                report["runs"].append(row)

    report["runs"].sort(
        key=lambda item: (item["macro_f1"], item["capacity_f1"], item["capacity_p"], -item["changed_rows"]),
        reverse=True,
    )
    report_path = args.output_dir / "capacity_pool_median_replace_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Baseline macro-F1: {base_macro:.10f}")
    print("macro_f1 capacity_f1 capacity_p capacity_r changed min_group mode margin")
    for row in report["runs"][:40]:
        print(
            f"{row['macro_f1']:.10f} {row['capacity_f1']:.10f} {row['capacity_p']:.10f} "
            f"{row['capacity_r']:.10f} {row['changed_rows']:7d} {row['min_group_size']:9d} "
            f"{row['mode']} {row['margin']:.3g}"
        )
    print(f"Wrote {report_path}")
    print(f"SHA-256: {sha256(report_path)}")


if __name__ == "__main__":
    main()
