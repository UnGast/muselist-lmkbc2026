#!/usr/bin/env python3
"""Evaluate capacity keep/drop verifier responses against a baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_object_list, read_jsonl, write_jsonl


def score_macro(summary: dict[str, dict[str, float]]) -> float:
    return summary["*** All Relations ***"]["macro-f1"]


def raw_content(row: dict[str, Any]) -> str:
    for key in ("raw", "content", "response", "completion", "text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


def parse_vote(row: dict[str, Any]) -> str:
    parsed = row.get("parsed")
    if parsed is None:
        parsed = parse_object_list(raw_content(row))
    text = " ".join(str(item).lower() for item in parsed)
    if re.search(r"\bkeep\b", text) and not re.search(r"\bdrop\b", text):
        return "keep"
    if re.search(r"\bdrop\b", text) and not re.search(r"\bkeep\b", text):
        return "drop"
    raw = raw_content(row).lower()
    if re.search(r"\bkeep\b", raw) and not re.search(r"\bdrop\b", raw):
        return "keep"
    if re.search(r"\bdrop\b", raw) and not re.search(r"\bkeep\b", raw):
        return "drop"
    return "unknown"


def apply_policy(
    baseline_rows: list[dict[str, Any]],
    votes: dict[tuple[int, int], Counter[str]],
    min_drop: int,
    max_keep: int | None,
    unknown_as_keep: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = []
    changes = []
    for row_index, row in enumerate(baseline_rows):
        new_row = dict(row)
        if row.get("Relation") != "hasCapacity":
            out.append(new_row)
            continue
        old = canonical_objects(row)
        new = []
        dropped = []
        for candidate_index, obj in enumerate(old):
            counter = votes.get((row_index, candidate_index), Counter())
            drop = counter["drop"]
            keep = counter["keep"]
            unknown = counter["unknown"]
            should_drop = drop >= min_drop and (max_keep is None or keep <= max_keep)
            if unknown and unknown_as_keep:
                should_drop = should_drop and keep + unknown <= (max_keep if max_keep is not None else 999999)
            if should_drop:
                dropped.append({"object": obj, "votes": dict(counter)})
            else:
                new.append(obj)
        if not new and old:
            # Avoid turning a capacity row empty unless every candidate met the policy.
            new = []
        if new != old:
            new_row["ObjectEntities"] = new
            changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "new": new, "dropped": dropped})
        out.append(new_row)
    return out, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--write-all", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    response_rows = read_jsonl(args.responses)
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    base_macro = score_macro(base_summary)

    votes: dict[tuple[int, int], Counter[str]] = defaultdict(Counter)
    raw_votes = []
    for row in response_rows:
        key = (int(row["row_index"]), int(row.get("candidate_index", 0)))
        vote = parse_vote(row)
        votes[key][vote] += 1
        raw_votes.append(
            {
                "row_index": key[0],
                "candidate_index": key[1],
                "sample_index": row.get("sample_index"),
                "SubjectEntity": row["SubjectEntity"],
                "CandidateCapacity": row.get("CandidateCapacity"),
                "vote": vote,
                "raw": raw_content(row),
            }
        )

    write_jsonl(args.output_dir / "capacity_candidate_verifier_raw_votes.jsonl", raw_votes)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "baseline_macro_f1": base_macro,
        "baseline_capacity": base_summary["hasCapacity"],
        "vote_distribution": dict(Counter(vote for item in raw_votes for vote in [item["vote"]])),
        "runs": [],
    }

    policies = []
    for min_drop in [1, 2, 3]:
        policies.append((min_drop, None, False))
        for max_keep in [0, 1]:
            policies.append((min_drop, max_keep, False))

    for min_drop, max_keep, unknown_as_keep in policies:
        candidate, changes = apply_policy(baseline_rows, votes, min_drop, max_keep, unknown_as_keep)
        summary = evaluate_predictions(candidate, gold_rows)
        stem = f"capacity_verify_drop{min_drop}_maxkeep{max_keep if max_keep is not None else 'any'}"
        run = {
            "min_drop": min_drop,
            "max_keep": max_keep,
            "unknown_as_keep": unknown_as_keep,
            "changed_rows": len(changes),
            "macro_f1": score_macro(summary),
            "capacity_f1": summary["hasCapacity"]["macro-f1"],
            "capacity_p": summary["hasCapacity"]["macro-p"],
            "capacity_r": summary["hasCapacity"]["macro-r"],
        }
        if changes and (args.write_all or run["macro_f1"] >= base_macro):
            output = args.output_dir / f"{stem}.jsonl"
            changes_path = args.output_dir / f"{stem}.changes.json"
            summary_path = args.output_dir / f"{stem}.summary.json"
            write_jsonl(output, candidate)
            changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            run.update(
                {
                    "output": str(output),
                    "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    "changes": str(changes_path),
                    "changes_sha256": hashlib.sha256(changes_path.read_bytes()).hexdigest(),
                    "summary": str(summary_path),
                    "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                }
            )
        report["runs"].append(run)

    report["runs"].sort(key=lambda item: (item["macro_f1"], item["capacity_f1"], item["capacity_p"]), reverse=True)
    report_path = args.output_dir / "capacity_candidate_verifier_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Baseline macro-F1: {base_macro:.10f}")
    print("macro_f1 capacity_f1 capacity_p capacity_r changed min_drop max_keep")
    for run in report["runs"]:
        print(
            f"{run['macro_f1']:.10f} {run['capacity_f1']:.10f} {run['capacity_p']:.10f} "
            f"{run['capacity_r']:.10f} {run['changed_rows']:7d} {run['min_drop']:8d} {run['max_keep']}"
        )
    print(f"Wrote {report_path}")
    print(f"SHA-256: {hashlib.sha256(report_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
