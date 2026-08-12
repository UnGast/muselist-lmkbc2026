#!/usr/bin/env python3
"""Test narrow country-border object surface canonicalization.

This is a deterministic diagnostic for official-label surface variants that
appear in the released train labels and current predictions. It does not add
new border facts; it only rewrites predicted object strings.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, read_jsonl, write_jsonl


SURFACE_MAP = {
    "china": "People's Republic of China",
    "cote d ivoire": "Ivory Coast",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row["Relation"] != "countryLandBordersCountry":
            continue
        old = canonical_objects(row)
        new = [SURFACE_MAP.get(normalize_string(value), value) for value in old]
        if old != new:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": "|".join(old),
                    "new": "|".join(new),
                }
            )

    write_jsonl(args.output, rows)
    summary = evaluate_predictions(rows, read_jsonl(args.gold))
    summary_path = args.output.with_suffix(".summary.json")
    changes_path = args.output.with_suffix(".changes.tsv")
    report_path = args.output.with_suffix(".report.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    with changes_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "old", "new"], delimiter="\t")
        writer.writeheader()
        writer.writerows(changes)

    report = {
        "input": str(args.predictions),
        "gold": str(args.gold),
        "output": str(args.output),
        "summary": str(summary_path),
        "changes": str(changes_path),
        "changed_rows": len(changes),
        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
        "border_f1": summary["countryLandBordersCountry"]["macro-f1"],
        "border_precision": summary["countryLandBordersCountry"]["macro-p"],
        "border_recall": summary["countryLandBordersCountry"]["macro-r"],
        "sha256": {
            "output": sha256(args.output),
            "summary": sha256(summary_path),
            "changes": sha256(changes_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({**report, "report": str(report_path), "report_sha256": sha256(report_path)}, indent=2))


if __name__ == "__main__":
    main()
