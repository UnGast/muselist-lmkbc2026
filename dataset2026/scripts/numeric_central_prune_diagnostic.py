#!/usr/bin/env python3
"""Diagnose generic central-value pruning for multi-prediction numeric rows."""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from pathlib import Path

from lmkbc_utils import evaluate_predictions, parse_float, read_jsonl, write_jsonl


def fmt(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.8g}"


def numeric_values(objects: list[object]) -> list[float]:
    values = []
    for obj in objects:
        parsed = parse_float(obj)
        if parsed is not None:
            values.append(parsed)
    return values


def central_values(values: list[float], policy: str, tolerance: float) -> list[str]:
    if len(values) <= 1:
        return [fmt(value) for value in values]
    center = statistics.median(values)
    if policy == "median":
        return [fmt(center)]
    if policy == "closest":
        best = min(values, key=lambda value: (abs(value - center), values.index(value)))
        return [fmt(best)]
    if policy == "band":
        kept = [value for value in values if center and abs(value - center) / abs(center) <= tolerance]
        if not kept:
            kept = [min(values, key=lambda value: abs(value - center))]
        out = []
        seen = set()
        for value in kept:
            text = fmt(value)
            if text not in seen:
                seen.add(text)
                out.append(text)
        return out
    raise ValueError(policy)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--write-best", action="store_true")
    args = parser.parse_args()

    rows0 = read_jsonl(args.input)
    gold = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    settings = []
    for relations in [("hasArea",), ("hasCapacity",), ("hasArea", "hasCapacity")]:
        settings.append((relations, "median", 0.0))
        settings.append((relations, "closest", 0.0))
        for tolerance in [0.05, 0.10, 0.15, 0.20, 0.25, 0.33, 0.50]:
            settings.append((relations, "band", tolerance))

    results = []
    best_rows = None
    for relations, policy, tolerance in settings:
        rows = copy.deepcopy(rows0)
        changed = 0
        before_values = 0
        after_values = 0
        for row in rows:
            if row["Relation"] not in relations:
                continue
            values = numeric_values(row.get("ObjectEntities", []))
            if len(values) <= 1:
                continue
            new = central_values(values, policy, tolerance)
            old_text = [str(obj) for obj in row.get("ObjectEntities", [])]
            if new != old_text:
                row["ObjectEntities"] = new
                changed += 1
                before_values += len(old_text)
                after_values += len(new)
        summary = evaluate_predictions(rows, gold)
        result = {
            "relations": list(relations),
            "policy": policy,
            "tolerance": tolerance,
            "changed_rows": changed,
            "before_values": before_values,
            "after_values": after_values,
            "macro_f1": summary["*** All Relations ***"]["macro-f1"],
            "hasArea_f1": summary["hasArea"]["macro-f1"],
            "hasCapacity_f1": summary["hasCapacity"]["macro-f1"],
        }
        results.append(result)
        if best_rows is None or result["macro_f1"] > best_rows[0]["macro_f1"]:
            best_rows = (result, rows, summary)

    report = {
        "input": str(args.input),
        "gold": str(args.gold),
        "hypothesis": "Multi-value numeric rows contain expansion tails; keeping a central value or cluster may improve precision without external knowledge.",
        "best": best_rows[0],
        "results": results,
    }
    report_path = args.output_dir / "numeric_central_prune_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(best_rows[0], indent=2, ensure_ascii=False))
    print(f"Wrote {report_path}")

    if args.write_best:
        out = args.output_dir / "numeric_central_prune_best.jsonl"
        write_jsonl(out, best_rows[1])
        out.with_suffix(".summary.json").write_text(json.dumps(best_rows[2], indent=2, ensure_ascii=False) + "\n")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
