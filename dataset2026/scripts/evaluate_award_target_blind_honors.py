#!/usr/bin/env python3
"""Evaluate exact target-title occurrence in target-blind honors lists."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import normalize_string, read_jsonl, write_jsonl


def awards(text: str) -> list[str]:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return []
    values = payload.get("Awards", []) if isinstance(payload, dict) else []
    return [str(value).strip() for value in values] if isinstance(values, list) else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    groups = defaultdict(list)
    for row in read_jsonl(args.responses):
        groups[(row["SubjectEntity"], row["candidate"])].append(row)

    gold_aliases = {}
    if args.gold:
        for row in read_jsonl(args.gold):
            if row.get("Relation") != "awardWonBy":
                continue
            aliases = set()
            for group in row.get("ObjectEntities", []):
                values = group if isinstance(group, list) else [group]
                aliases.update(normalize_string(str(value)) for value in values)
            gold_aliases[str(row["SubjectEntity"])] = aliases

    tp = fp = tn = fn = 0
    per_subject = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    audit = []
    accepted = []
    for (subject, candidate), rows in groups.items():
        target = normalize_string(subject)
        reconstructed = [awards(raw_content(row)) for row in rows]
        support = sum(target in {normalize_string(value) for value in values} for values in reconstructed)
        pred = support >= 2
        truth = (
            normalize_string(candidate) in gold_aliases.get(subject, set())
            if args.gold else bool(rows[0]["gate_label"])
        )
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
            "reconstructed_awards": reconstructed,
            "target_support": support,
            "accepted": pred,
            "bucket": bucket,
        })
        if pred:
            accepted.append({
                "SubjectEntity": subject,
                "Relation": "awardWonBy",
                "candidate": candidate,
                "gate_label": truth,
            })

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    subjects_with_tp = sum(values["tp"] > 0 for values in per_subject.values())
    report = {
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "pairs": len(groups),
        "truth_source": "official evaluator alias groups" if args.gold else "source gate labels",
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "subjects_with_tp": subjects_with_tp,
        "per_subject": dict(per_subject),
        "policy": (
            f"accept iff normalized exact target award title occurs in at least 2 of "
            f"{max((len(rows) for rows in groups.values()), default=0)} target-blind honors lists"
        ),
        "gate": "precision >= 0.85, recall >= 0.35, true positives on at least 5 awards",
        "passes": precision >= 0.85 and recall >= 0.35 and subjects_with_tp >= 5,
    }
    write_jsonl(args.output_dir / "audit.jsonl", audit)
    write_jsonl(args.output_dir / "accepted.jsonl", accepted)
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
