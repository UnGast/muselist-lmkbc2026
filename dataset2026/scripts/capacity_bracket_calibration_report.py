#!/usr/bin/env python3
"""Score capacity bracket votes against gold capacity brackets."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import parse_float, parse_object_list, read_jsonl


RANGES = {
    "small_under_1000": (float("-inf"), 1000.0),
    "low_1000_4999": (1000.0, 5000.0),
    "mid_5000_9999": (5000.0, 10000.0),
    "large_10000_19999": (10000.0, 20000.0),
    "major_20000_39999": (20000.0, 40000.0),
    "huge_40000_plus": (40000.0, float("inf")),
}
KNOWN = set(RANGES)
ALL = sorted(KNOWN | {"unknown"})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def bracket_for_number(value: float) -> str | None:
    for name, (lo, hi) in RANGES.items():
        if lo <= value < hi:
            return name
    return None


def gold_brackets(row: dict[str, Any]) -> set[str]:
    out = set()
    for obj in row.get("ObjectEntities", []):
        value = parse_float(obj[0] if isinstance(obj, list) and obj else obj)
        if value is None:
            continue
        bracket = bracket_for_number(value)
        if bracket:
            out.add(bracket)
    return out


def parsed_brackets(row: dict[str, Any]) -> list[str]:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(raw_content(row))
    out = []
    for value in parsed:
        text = str(value).strip()
        if text in ALL:
            out.append(text)
    return out or ["unknown"]


def vote_counts(responses: Path) -> dict[tuple[str, str], Counter[str]]:
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in read_jsonl(responses):
        row_key = key(row)
        for bracket in parsed_brackets(row):
            counts[row_key][bracket] += 1
    return counts


def allowed_brackets(counts: Counter[str], policy: str, min_votes: int) -> set[str]:
    known_counts = {name: count for name, count in counts.items() if name in KNOWN and count >= min_votes}
    if not known_counts:
        return set()
    if policy == "voted":
        return set(known_counts)
    if policy == "top":
        max_count = max(known_counts.values())
        return {name for name, count in known_counts.items() if count == max_count}
    raise ValueError(policy)


def score_policy(gold_rows: list[dict[str, Any]], counts_by_key: dict[tuple[str, str], Counter[str]], policy: str, min_votes: int) -> dict[str, Any]:
    rows = 0
    covered = 0
    abstained_gold = 0
    correct = 0
    incorrect = 0
    empty_gold = 0
    examples = []
    for row in gold_rows:
        if row.get("Relation") != "hasCapacity":
            continue
        rows += 1
        gold = gold_brackets(row)
        if not gold:
            empty_gold += 1
            continue
        allowed = allowed_brackets(counts_by_key.get(key(row), Counter()), policy, min_votes)
        if not allowed:
            abstained_gold += 1
            continue
        covered += 1
        hit = bool(allowed & gold)
        if hit:
            correct += 1
        else:
            incorrect += 1
            if len(examples) < 20:
                examples.append(
                    {
                        "SubjectEntity": row["SubjectEntity"],
                        "gold_brackets": sorted(gold),
                        "allowed_brackets": sorted(allowed),
                        "votes": dict(counts_by_key.get(key(row), Counter())),
                    }
                )
    precision = correct / covered if covered else 0.0
    recall = correct / (rows - empty_gold) if rows > empty_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "policy": policy,
        "min_votes": min_votes,
        "rows": rows,
        "empty_gold": empty_gold,
        "covered_gold_rows": covered,
        "abstained_gold_rows": abstained_gold,
        "correct_gold_bracket_covered": correct,
        "incorrect_gold_bracket_covered": incorrect,
        "precision_when_nonempty": precision,
        "recall": recall,
        "f1": f1,
        "incorrect_examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--validation-policy-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    counts = vote_counts(args.responses)
    gold_rows = read_jsonl(args.gold)
    policies = [score_policy(gold_rows, counts, policy, min_votes) for policy in ("voted", "top") for min_votes in (1, 2, 3)]
    best = max(policies, key=lambda row: (row["f1"], row["precision_when_nonempty"], row["recall"]))
    report: dict[str, Any] = {
        "goal": "train-calibrate capacity bracket threshold",
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "gold_sha256": sha256(args.gold),
        "policy_scores": policies,
        "best_train_policy": best,
        "decision_hint": "Use train policy only if validation policy with same settings improves and hidden-test churn is plausible.",
    }
    if args.validation_policy_report and args.validation_policy_report.exists():
        validation = json.loads(args.validation_policy_report.read_text(encoding="utf-8"))
        report["validation_policy_report"] = str(args.validation_policy_report)
        report["validation_policy_report_sha256"] = sha256(args.validation_policy_report)
        report["validation_policy_reports"] = validation.get("reports", [])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output), "best_train_policy": best}, indent=2))


if __name__ == "__main__":
    main()
