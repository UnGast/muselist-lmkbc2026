#!/usr/bin/env python3
"""Evaluate coarse bracket votes as selectors over saved Muse candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lmkbc_utils import evaluate_matching_predictions, parse_float, read_jsonl, write_jsonl


LABELS = ("under1000", "1000-4999", "5000-9999", "10000-19999", "20000-39999", "40000plus")


def bracket(value: str) -> str | None:
    number = parse_float(value)
    if number is None:
        return None
    if number < 1000:
        return "under1000"
    if number < 5000:
        return "1000-4999"
    if number < 10000:
        return "5000-9999"
    if number < 20000:
        return "10000-19999"
    if number < 40000:
        return "20000-39999"
    return "40000plus"


def response_label(row: dict) -> str:
    text = str(row.get("raw") or row.get("content") or "").lower().replace("_", "")
    for label in LABELS:
        if label in text.replace(" ", ""):
            return label
    if re.search(r"\bunknown\b", text):
        return "unknown"
    return "invalid"


def metric(rows: list[dict], gold: list[dict]) -> dict:
    score = evaluate_matching_predictions(rows, gold)["hasCapacity"]
    return {"macro_f1": score["macro-f1"], "macro_precision": score["macro-p"],
            "macro_recall": score["macro-r"], "empty_predictions": score["#empty preds"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--candidates", type=Path, required=True,
                        help="candidate_audit.jsonl with final and ranked_alternatives")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    all_candidates = {str(row["SubjectEntity"]): row for row in read_jsonl(args.candidates)}
    by_subject: dict[str, list[dict]] = defaultdict(list)
    response_rows = read_jsonl(args.responses)
    for row in response_rows:
        by_subject[str(row["SubjectEntity"])].append(row)
    ordered_subjects = []
    for row in sorted(response_rows, key=lambda x: (int(x.get("row_index", 0)), int(x.get("sample_index", 0)))):
        subject = str(row["SubjectEntity"])
        if subject not in ordered_subjects:
            ordered_subjects.append(subject)
    if args.limit:
        ordered_subjects = ordered_subjects[:args.limit]
    candidate_rows = [all_candidates[subject] for subject in ordered_subjects if subject in all_candidates]

    policies: dict[str, list[dict]] = defaultdict(list)
    audit = []
    for item in candidate_rows:
        subject = str(item["SubjectEntity"])
        final = [str(x) for x in item.get("final", [])]
        pool = []
        for value in final + [str(x) for x in item.get("ranked_alternatives", [])]:
            if value not in pool:
                pool.append(value)
        frames = sorted(by_subject.get(subject, []), key=lambda x: int(x.get("sample_index", 0)))
        labels = [response_label(frame) for frame in frames]
        valid = [label for label in labels if label in LABELS]
        counts = Counter(valid)
        majority = counts.most_common(1)[0][0] if counts and counts.most_common(1)[0][1] >= 2 else None
        base = {"SubjectEntity": subject, "Relation": "hasCapacity"}
        policies["baseline_final"].append({**base, "ObjectEntities": final[:1]})

        chosen_by_policy = {}
        policy_labels = {f"view_{index}": labels[index] if index < len(labels) else None for index in range(3)}
        policy_labels["majority"] = majority
        for name, selected_label in policy_labels.items():
            matching = [value for value in pool if bracket(value) == selected_label]
            chosen = matching[:1] if matching else final[:1]
            policies[name].append({**base, "ObjectEntities": chosen})
            chosen_by_policy[name] = chosen
        audit.append({"SubjectEntity": subject, "labels": labels, "vote_counts": dict(counts),
                      "majority": majority, "candidate_pool": pool, "candidate_brackets": [bracket(x) for x in pool],
                      "selected": chosen_by_policy})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_policies = {}
    gold = read_jsonl(args.gold)
    for name, rows in sorted(policies.items()):
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        report_policies[name] = {**metric(rows, gold), "predictions": str(path),
                                 "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    audit_path = args.output_dir / "audit.jsonl"
    write_jsonl(audit_path, audit)
    report = {"purpose": "Released-train-only Muse bracket selector gate.", "subjects": len(candidate_rows),
              "responses": str(args.responses), "candidates": str(args.candidates),
              "policies": report_policies, "audit": str(audit_path)}
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
