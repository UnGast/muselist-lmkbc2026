#!/usr/bin/env python3
"""Evaluate award-title-blind identity responses against released-train audit labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def parse(raw: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    rows = []
    for response in read_jsonl(args.responses):
        parsed = parse(str(response.get("raw", "")))
        same = parsed.get("same_entity") is True
        kind = str(response["oracle_kind"])
        rows.append({
            "request_id": response["request_id"],
            "SubjectEntity": response["SubjectEntity"],
            "candidate": response["candidate"],
            "oracle_kind": kind,
            "source_support": response["source_support"],
            "predicted_same_entity": same,
            "predicted_novel": not same,
            "matching_reference": parsed.get("matching_reference"),
            "raw": response.get("raw", ""),
        })
    write_jsonl(args.output_dir / "audit.jsonl", rows)
    scoped = [row for row in rows if row["oracle_kind"] in {"new_gold_entity", "alias_of_covered_gold_entity"}]
    tp = sum(row["oracle_kind"] == "new_gold_entity" and row["predicted_novel"] for row in scoped)
    fp = sum(row["oracle_kind"] == "alias_of_covered_gold_entity" and row["predicted_novel"] for row in scoped)
    fn = sum(row["oracle_kind"] == "new_gold_entity" and not row["predicted_novel"] for row in scoped)
    tn = sum(row["oracle_kind"] == "alias_of_covered_gold_entity" and not row["predicted_novel"] for row in scoped)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    report = {
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "rows": len(rows),
        "oracle_counts": dict(Counter(row["oracle_kind"] for row in rows)),
        "scope": "new_gold_entity versus alias_of_covered_gold_entity; not_gold excluded",
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "novel_precision": precision,
        "novel_recall": recall,
        "passes": precision >= 0.80 and recall >= 0.60,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
