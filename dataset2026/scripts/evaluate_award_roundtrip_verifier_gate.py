#!/usr/bin/env python3
"""Score strict structured acceptance for the award round-trip verifier gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import normalize_string, read_jsonl


def accepted(row: dict) -> bool:
    try:
        value = json.loads(raw_content(row))
    except (json.JSONDecodeError, TypeError):
        return False
    if value.get("verified") is not True:
        return False
    edition = str(value.get("edition") or "").strip()
    source = str(value.get("source_key") or "").strip()
    reverse = normalize_string(str(value.get("reverse_recipient") or ""))
    candidate = normalize_string(str(row.get("candidate") or ""))
    return bool(edition and source and reverse and reverse == candidate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.responses)
    tp = fp = tn = fn = 0
    per_subject = {}
    for row in rows:
        truth = bool(row.get("gate_label"))
        pred = accepted(row)
        bucket = per_subject.setdefault(row["SubjectEntity"], {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
        name = "tp" if truth and pred else "fp" if pred else "fn" if truth else "tn"
        bucket[name] += 1
        if name == "tp": tp += 1
        elif name == "fp": fp += 1
        elif name == "tn": tn += 1
        else: fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    report = {
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "rows": len(rows), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "per_subject": per_subject,
        "gate": "scale only if precision >= 0.85, recall >= 0.50, and at least 5 subjects have a true positive",
        "passes": precision >= 0.85 and recall >= 0.50 and sum(v["tp"] > 0 for v in per_subject.values()) >= 5,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
