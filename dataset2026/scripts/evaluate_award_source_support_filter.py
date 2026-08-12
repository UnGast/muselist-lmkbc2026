#!/usr/bin/env python3
"""Filter an award candidate set by normalized support across prediction sources."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    key = lambda r: (str(r["SubjectEntity"]), str(r["Relation"]))
    base_rows = [r for r in read_jsonl(args.base) if r.get("Relation") == "awardWonBy"]
    source_maps = []
    for path in args.sources:
        source_maps.append({key(r): {normalize_string(str(v)) for v in r.get("ObjectEntities", [])}
                            for r in read_jsonl(path) if r.get("Relation") == "awardWonBy"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"base": str(args.base), "gold": str(args.gold),
              "sources": [str(p) for p in args.sources], "policies": {}}
    gold = read_jsonl(args.gold)
    for threshold in range(0, len(source_maps) + 1):
        rows = []
        for row in base_rows:
            item = key(row)
            values = []
            for value in row.get("ObjectEntities", []):
                folded = normalize_string(str(value))
                support = sum(folded in source.get(item, set()) for source in source_maps)
                if support >= threshold:
                    values.append(str(value))
            rows.append({"SubjectEntity": item[0], "Relation": item[1], "ObjectEntities": values})
        path = args.output_dir / f"support_min{threshold}.predictions.jsonl"
        write_jsonl(path, rows)
        score = evaluate_matching_predictions(rows, gold)["awardWonBy"]
        report["policies"][str(threshold)] = {
            "macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
            "macro_recall": score["macro-r"], "avg_predictions": score["avg. #preds"],
            "empty_predictions": score["#empty preds"], "predictions": str(path),
            "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    report_path = args.output_dir / "award_source_support_filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
