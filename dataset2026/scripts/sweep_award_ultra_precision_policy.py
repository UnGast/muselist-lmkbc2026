#!/usr/bin/env python3
"""Evaluate fixed policies for award_ultra_precision response files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)
from prune_award_artifacts import (
    is_model_artifact,
    is_repeated_fragment_artifact,
    is_subject_echo,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def dedupe(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        norm = normalize_string(value)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(value)
    return out


def should_drop_object(
    value: str,
    subject: str,
    *,
    drop_model_artifacts: bool,
    drop_subject_echoes: bool,
    drop_repeated_fragments: bool,
) -> bool:
    return (
        (drop_model_artifacts and is_model_artifact(value))
        or (drop_subject_echoes and is_subject_echo(value, subject))
        or (drop_repeated_fragments and is_repeated_fragment_artifact(value))
    )


def parse_response_votes(
    responses: list[dict[str, Any]],
    *,
    drop_model_artifacts: bool,
    drop_subject_echoes: bool,
    drop_repeated_fragments: bool,
) -> tuple[dict[tuple[str, str], dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    votes: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    raw_rows: list[dict[str, Any]] = []
    for row in responses:
        if row.get("Relation") != "awardWonBy":
            continue
        subject = row["SubjectEntity"]
        raw = raw_content(row)
        parsed = parse_object_list(raw)
        cleaned = [
            obj
            for obj in parsed
            if not should_drop_object(
                obj,
                subject,
                drop_model_artifacts=drop_model_artifacts,
                drop_subject_echoes=drop_subject_echoes,
                drop_repeated_fragments=drop_repeated_fragments,
            )
        ]
        raw_rows.append(
            {
                "request_id": row.get("request_id"),
                "row_index": row.get("row_index"),
                "sample_index": row.get("sample_index"),
                "SubjectEntity": subject,
                "Relation": row["Relation"],
                "raw": raw,
                "parsed": parsed,
                "cleaned": cleaned,
            }
        )
        key = (subject, row["Relation"])
        seen_in_sample = set()
        for obj in cleaned:
            norm = normalize_string(obj)
            if not norm or norm in seen_in_sample:
                continue
            seen_in_sample.add(norm)
            entry = votes[key].setdefault(norm, {"display": obj, "count": 0, "samples": []})
            entry["count"] += 1
            entry["samples"].append(row.get("sample_index"))
    return votes, raw_rows


def voted_objects(votes: dict[str, dict[str, Any]], min_count: int) -> list[str]:
    kept = [
        (int(entry["count"]), normalize_string(entry["display"]), entry["display"])
        for entry in votes.values()
        if int(entry["count"]) >= min_count
    ]
    return [display for _, _, display in sorted(kept, key=lambda item: (-item[0], item[1]))]


def build_candidate(
    baseline: list[dict[str, Any]],
    votes_by_key: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    min_count: int,
    mode: str,
    cap: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = deepcopy(baseline)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("Relation") != "awardWonBy":
            continue
        old = canonical_objects(row)
        source = voted_objects(votes_by_key.get(row_key(row), {}), min_count)
        source_norms = {normalize_string(value) for value in source}
        old_norms = {normalize_string(value) for value in old}
        if mode == "replace":
            new = source
        elif mode == "union":
            new = dedupe(old + source)
        elif mode == "union_new_first":
            new = dedupe(source + old)
        elif mode == "intersection":
            new = [value for value in old if normalize_string(value) in source_norms]
        elif mode == "new_only":
            new = [value for value in source if normalize_string(value) not in old_norms]
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        if cap:
            new = new[:cap]
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "mode": mode,
                    "min_count": min_count,
                    "cap": cap,
                    "old_count": len(old),
                    "source_count": len(source),
                    "new_count": len(new),
                    "old": "|".join(old),
                    "source": "|".join(source),
                    "new": "|".join(new),
                }
            )
    return rows, changes


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-counts", default="1,2,3")
    parser.add_argument("--caps", default="0,25,40,60,80")
    parser.add_argument("--drop-model-artifacts", action="store_true")
    parser.add_argument("--drop-subject-echoes", action="store_true")
    parser.add_argument("--drop-repeated-fragment-artifacts", action="store_true")
    args = parser.parse_args()

    responses = read_jsonl(args.responses)
    baseline = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    votes_by_key, raw_rows = parse_response_votes(
        responses,
        drop_model_artifacts=args.drop_model_artifacts,
        drop_subject_echoes=args.drop_subject_echoes,
        drop_repeated_fragments=args.drop_repeated_fragment_artifacts,
    )
    write_jsonl(args.output_dir / "parsed_responses.jsonl", raw_rows)

    baseline_summary = evaluate_predictions(baseline, gold)
    report: dict[str, Any] = {
        "responses": str(args.responses),
        "baseline": str(args.baseline),
        "gold": str(args.gold),
        "response_rows": len(responses),
        "covered_award_rows": len(votes_by_key),
        "min_counts": args.min_counts,
        "caps": args.caps,
        "cleanup": {
            "drop_model_artifacts": args.drop_model_artifacts,
            "drop_subject_echoes": args.drop_subject_echoes,
            "drop_repeated_fragment_artifacts": args.drop_repeated_fragment_artifacts,
        },
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_award_f1": baseline_summary["awardWonBy"]["macro-f1"],
        "runs": [],
    }

    min_counts = [int(value) for value in args.min_counts.split(",") if value.strip()]
    caps = [int(value) for value in args.caps.split(",") if value.strip()]
    modes = ["replace", "union", "union_new_first", "intersection", "new_only"]
    for min_count in min_counts:
        for mode in modes:
            for cap in caps:
                if mode == "intersection" and cap:
                    continue
                name = f"award_ultra_{mode}_m{min_count}_cap{cap or 'all'}"
                rows, changes = build_candidate(
                    baseline,
                    votes_by_key,
                    min_count=min_count,
                    mode=mode,
                    cap=cap,
                )
                output = args.output_dir / f"{name}.jsonl"
                write_jsonl(output, rows)
                summary = evaluate_predictions(rows, gold)
                summary_path = output.with_suffix(".summary.json")
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
                changes_path = output.with_suffix(".changes.tsv")
                write_tsv(
                    changes_path,
                    changes,
                    [
                        "SubjectEntity",
                        "mode",
                        "min_count",
                        "cap",
                        "old_count",
                        "source_count",
                        "new_count",
                        "old",
                        "source",
                        "new",
                    ],
                )
                report["runs"].append(
                    {
                        "name": name,
                        "mode": mode,
                        "min_count": min_count,
                        "cap": cap,
                        "output": str(output),
                        "summary": str(summary_path),
                        "changes": str(changes_path),
                        "changed_rows": len(changes),
                        "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                        "award_f1": summary["awardWonBy"]["macro-f1"],
                        "award_p": summary["awardWonBy"]["macro-p"],
                        "award_r": summary["awardWonBy"]["macro-r"],
                        "sha256": sha256(output),
                    }
                )

    report["runs"].sort(key=lambda item: (item["macro_f1"], item["award_f1"]), reverse=True)
    report_path = args.output_dir / "award_ultra_precision_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "top": report["runs"][:10]}, indent=2, ensure_ascii=False))
    print(f"Report SHA-256: {sha256(report_path)}")


if __name__ == "__main__":
    main()
