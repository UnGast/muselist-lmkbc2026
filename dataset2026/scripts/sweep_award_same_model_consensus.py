#!/usr/bin/env python3
"""Sweep same-model award object consensus across saved prediction files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    read_jsonl,
    write_jsonl,
)


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def object_votes(paths: list[Path]) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    votes: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in paths:
        for row in read_jsonl(path):
            if row.get("Relation") != "awardWonBy":
                continue
            key = row_key(row)
            seen_in_source = set()
            for obj in canonical_objects(row):
                norm = normalize_string(obj)
                if not norm or norm in seen_in_source:
                    continue
                seen_in_source.add(norm)
                entry = votes[key].setdefault(norm, {"display": obj, "count": 0, "sources": []})
                entry["count"] += 1
                entry["sources"].append(str(path))
    return votes


def voted_objects(votes: dict[str, dict[str, Any]], min_votes: int) -> list[str]:
    kept = [
        (entry["count"], normalize_string(entry["display"]), entry["display"])
        for entry in votes.values()
        if int(entry["count"]) >= min_votes
    ]
    return [display for _, _, display in sorted(kept, key=lambda item: (-item[0], item[1]))]


def dedupe(values: list[str]) -> list[str]:
    out = []
    seen = set()
    for value in values:
        norm = normalize_string(value)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(value)
    return out


def build_candidate(
    baseline: list[dict[str, Any]],
    votes_by_key: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    min_votes: int,
    mode: str,
    cap: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = deepcopy(baseline)
    changes = []
    for row in rows:
        if row["Relation"] != "awardWonBy":
            continue
        key = row_key(row)
        old = canonical_objects(row)
        voted = voted_objects(votes_by_key.get(key, {}), min_votes)
        voted_norms = {normalize_string(value) for value in voted}
        if mode == "replace":
            new = voted
        elif mode == "intersection":
            new = [value for value in old if normalize_string(value) in voted_norms]
        elif mode == "union":
            new = dedupe(old + voted)
        elif mode == "union_new_first":
            new = dedupe(voted + old)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        if cap:
            new = new[:cap]
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old_count": len(old),
                    "new_count": len(new),
                    "old": "|".join(old),
                    "new": "|".join(new),
                }
            )
    return rows, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-votes", default="2,3,4,5,6")
    parser.add_argument("--caps", default="0,25,40,60,80,100")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    votes_by_key = object_votes(args.source)
    min_votes_values = [int(value) for value in args.min_votes.split(",") if value.strip()]
    cap_values = [int(value) for value in args.caps.split(",") if value.strip()]
    modes = ["replace", "intersection", "union", "union_new_first"]

    report = {
        "baseline": str(args.baseline),
        "gold": str(args.gold),
        "sources": [str(path) for path in args.source],
        "source_count": len(args.source),
        "runs": [],
    }
    baseline_summary = evaluate_predictions(baseline, gold)
    report["baseline_macro_f1"] = baseline_summary["*** All Relations ***"]["macro-f1"]
    report["baseline_award_f1"] = baseline_summary["awardWonBy"]["macro-f1"]

    for min_votes in min_votes_values:
        for mode in modes:
            for cap in cap_values:
                if mode == "intersection" and cap:
                    continue
                name = f"award_consensus_{mode}_v{min_votes}_cap{cap or 'all'}"
                output = args.output_dir / f"{name}.jsonl"
                rows, changes = build_candidate(
                    baseline,
                    votes_by_key,
                    min_votes=min_votes,
                    mode=mode,
                    cap=cap,
                )
                write_jsonl(output, rows)
                summary = evaluate_predictions(rows, gold)
                summary_path = output.with_suffix(".summary.json")
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
                changes_path = output.with_suffix(".changes.tsv")
                with changes_path.open("w", newline="") as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=["SubjectEntity", "old_count", "new_count", "old", "new"],
                        delimiter="\t",
                    )
                    writer.writeheader()
                    writer.writerows(changes)
                report["runs"].append(
                    {
                        "name": name,
                        "mode": mode,
                        "min_votes": min_votes,
                        "cap": cap,
                        "output": str(output),
                        "summary": str(summary_path),
                        "changes": str(changes_path),
                        "changed_rows": len(changes),
                        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                        "award_f1": summary["awardWonBy"]["macro-f1"],
                        "award_p": summary["awardWonBy"]["macro-p"],
                        "award_r": summary["awardWonBy"]["macro-r"],
                        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    }
                )

    report["runs"].sort(key=lambda row: (row["macro_f1"], row["award_f1"]), reverse=True)
    report_path = args.output_dir / "award_same_model_consensus_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "top": report["runs"][:10]}, indent=2, ensure_ascii=False))
    print(f"Report SHA-256: {hashlib.sha256(report_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
