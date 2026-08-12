#!/usr/bin/env python3
"""Test narrow stock-exchange surface canonicalization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, read_jsonl, write_jsonl


SURFACE_MAP = {
    "ASX": "Australian Securities Exchange",
    "NZX": "New Zealand Exchange",
    "SIX Swiss Exchange": "Swiss Stock Exchange",
    "Borsa Italiana": "Italian Stock Exchange",
    "NASDAQ": "Nasdaq",
    "OTCQB": "OTC Markets Group",
    "Tadawul": "Saudi Stock Exchange",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row["Relation"] != "companyTradesAtStockExchange":
            continue
        old = canonical_objects(row)
        new = [SURFACE_MAP.get(value, value) for value in old]
        if old != new:
            row["ObjectEntities"] = new
            changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "new": new})

    write_jsonl(args.output, rows)
    args.output.with_suffix(".changes.jsonl").write_text(
        "\n".join(json.dumps(change, ensure_ascii=False) for change in changes) + "\n"
    )
    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        )
        print(f"Macro-F1 {summary['*** All Relations ***']['macro-f1']:.10f}")
        print(f"Stock F1 {summary['companyTradesAtStockExchange']['macro-f1']:.10f}")
    print(f"Changed {len(changes)} rows")


if __name__ == "__main__":
    main()
