#!/usr/bin/env python3
"""Recover repeated year/season recipient rolls from saved award reasoning."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from import_responses_final_json import raw_content
from lmkbc_utils import (
    evaluate_matching_predictions,
    normalize_string,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


YEAR_LINE = re.compile(r"^\s*(?:[-*]\s*)?(?:19|20)\d{2}(?:\s*[-–/]\s*\d{2,4})?\s*[:–—-]\s*(.+?)\s*$")
NOISE = re.compile(r"\b(?:actually|maybe|perhaps|probably|wait|hmm|not sure|let's|i think|could be)\b", re.I)
TRIM = re.compile(r"\s*(?:\?|\bActually\b|\bWait\b|\bHmm\b|\bMaybe\b|\bPerhaps\b).*$", re.I)


def clean_candidate(value: str) -> str:
    value = TRIM.sub("", value).strip(" \t-*.;:")
    value = re.sub(r"^\d+[.)]\s*", "", value)
    value = re.sub(r"\s+\([^)]*(?:winner|year|season)[^)]*\)\s*$", "", value, flags=re.I)
    if not value or NOISE.search(value) or len(value) > 90:
        return ""
    if any(ch.isdigit() for ch in value):
        return ""
    words = value.split()
    if not 1 <= len(words) <= 9:
        return ""
    return value


def reasoning_candidates(reasoning: str) -> list[str]:
    result: list[str] = []
    for line in reasoning.splitlines():
        match = YEAR_LINE.match(line)
        if not match:
            continue
        payload = TRIM.sub("", match.group(1)).strip()
        for part in re.split(r"\s*[,;]\s*", payload):
            candidate = clean_candidate(part)
            if candidate:
                result.append(candidate)
    return result


def union(left: list[str], right: list[str]) -> list[str]:
    seen: set[str] = set()
    result = []
    for value in left + right:
        key = normalize_string(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def score(rows: list[dict], gold: list[dict]) -> dict:
    return evaluate_matching_predictions(rows, gold)["awardWonBy"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-support", type=int, default=8)
    args = parser.parse_args()

    gold = read_jsonl(args.gold)
    response_rows = read_jsonl(args.responses)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policies: dict[str, list[dict]] = {}
    audit = []
    for threshold in range(1, args.max_support + 1):
        reasoning_rows = []
        union_rows = []
        for row in response_rows:
            direct = parse_object_list(raw_content(row))
            recovered = reasoning_candidates(str(row.get("reasoning") or ""))
            counts = Counter(normalize_string(value) for value in recovered)
            surface: dict[str, str] = {}
            for value in recovered:
                surface.setdefault(normalize_string(value), value)
            selected = [surface[key] for key, count in counts.most_common() if key and count >= threshold]
            base = {"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy"}
            reasoning_rows.append({**base, "ObjectEntities": selected})
            union_rows.append({**base, "ObjectEntities": union(direct, selected)})
            if threshold == 1:
                audit.append({
                    "SubjectEntity": row["SubjectEntity"],
                    "direct_count": len(direct),
                    "reasoning_occurrences": len(recovered),
                    "reasoning_unique": len(counts),
                    "top_support": counts.most_common(20),
                })
        policies[f"reasoning_min{threshold}"] = reasoning_rows
        policies[f"union_min{threshold}"] = union_rows

    report_policies = {}
    for name, rows in policies.items():
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        metrics = score(rows, gold)
        report_policies[name] = {
            "macro_f1": metrics["macro-f1"],
            "macro_precision": metrics["macro-p"],
            "macro_recall": metrics["macro-r"],
            "avg_predictions": metrics["avg. #preds"],
            "empty_predictions": metrics["#empty preds"],
            "predictions": str(path),
            "predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    audit_path = args.output_dir / "reasoning_roll_audit.jsonl"
    write_jsonl(audit_path, audit)
    best = max(report_policies, key=lambda name: (
        report_policies[name]["macro_f1"],
        report_policies[name]["macro_precision"],
        -report_policies[name]["avg_predictions"],
        name,
    ))
    report = {
        "purpose": "Train-only deterministic recovery of explicitly year-anchored recipient rolls from saved Muse reasoning.",
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "policies": report_policies,
        "best_policy": best,
        "best": report_policies[best],
        "audit": str(audit_path),
    }
    report_path = args.output_dir / "award_reasoning_roll_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
