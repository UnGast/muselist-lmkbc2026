#!/usr/bin/env python3
"""Score frozen 2-of-3 target-title selection on a balanced award gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import normalize_string, read_jsonl, write_jsonl


def choice(text: str) -> str:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return ""
    return str(payload.get("Choice", "")).strip() if isinstance(payload, dict) else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    for row in read_jsonl(args.responses):
        groups[(row["SubjectEntity"], row["candidate"])].append(row)

    tp = fp = tn = fn = 0
    per_subject = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    audit = []
    accepted_rows = []
    for (subject, candidate), rows in groups.items():
        counts = Counter(normalize_string(choice(row and raw_content(row))) for row in rows)
        support = counts[normalize_string(subject)]
        pred = support >= 2
        truth = bool(rows[0]["gate_label"])
        bucket = "tp" if truth and pred else "fp" if pred else "fn" if truth else "tn"
        per_subject[subject][bucket] += 1
        if bucket == "tp": tp += 1
        elif bucket == "fp": fp += 1
        elif bucket == "tn": tn += 1
        else: fn += 1
        audit.append({
            "SubjectEntity": subject,
            "candidate": candidate,
            "gate_label": truth,
            "choices": [choice(raw_content(row)) for row in rows],
            "target_support": support,
            "accepted": pred,
            "bucket": bucket,
        })
        if pred:
            accepted_rows.append({
                "SubjectEntity": subject,
                "Relation": "awardWonBy",
                "candidate": candidate,
                "gate_label": truth,
            })

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    report = {
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "pairs": len(groups),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "subjects_with_tp": sum(values["tp"] > 0 for values in per_subject.values()),
        "per_subject": dict(per_subject),
        "policy": "accept candidate iff target award receives at least 2 of 3 reverse-discrimination votes",
        "gate": "precision >= 0.85, recall >= 0.50, true positives on at least 5 awards",
        "passes": precision >= 0.85 and recall >= 0.50 and sum(
            values["tp"] > 0 for values in per_subject.values()
        ) >= 5,
    }
    write_jsonl(args.output_dir / "audit.jsonl", audit)
    write_jsonl(args.output_dir / "accepted.jsonl", accepted_rows)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
