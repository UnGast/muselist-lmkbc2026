#!/usr/bin/env python3
"""Sweep merge policies for numeric response packs against a baseline."""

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
    aggregate_samples,
    canonical_objects,
    evaluate_predictions,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def parse_responses(responses: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, str], list[list[str]]]]:
    raw_rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    for row in read_jsonl(responses):
        raw = raw_content(row)
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(raw)
        if not any(parse_float(value) is not None for value in parsed):
            parsed = parse_numeric_candidates(raw)
        parsed = [str(value) for value in parsed if parse_float(value) is not None]
        key = (row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
        raw_rows.append(
            {
                "request_id": row.get("request_id"),
                "sample_index": row.get("sample_index"),
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "raw": raw,
                "parsed": "|".join(parsed),
            }
        )
    return raw_rows, grouped


def dedupe(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = str(value).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def choose(old: list[str], new: list[str], mode: str) -> list[str]:
    if mode == "replace_covered":
        return new
    if mode == "fallback_empty":
        return new if not old and new else old
    if mode == "fallback_nonempty":
        return new if new else old
    if mode == "union":
        return dedupe(old + new)
    if mode == "intersection":
        new_set = set(new)
        return [value for value in old if value in new_set]
    raise ValueError(mode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relation", default="hasCapacity")
    parser.add_argument("--min-counts", default="1,2,3")
    parser.add_argument("--modes", default="replace_covered,fallback_empty,fallback_nonempty,union,intersection")
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    raw_rows, grouped = parse_responses(args.responses)
    min_counts = [int(value) for value in args.min_counts.split(",") if value.strip()]
    modes = [value.strip() for value in args.modes.split(",") if value.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_tsv(
        args.output_dir / "parsed_responses.tsv",
        raw_rows,
        ["request_id", "sample_index", "SubjectEntity", "Relation", "raw", "parsed"],
    )
    baseline_summary = evaluate_predictions(baseline_rows, gold_rows)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "gold": str(args.gold),
        "relation": args.relation,
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": baseline_summary[args.relation]["macro-f1"],
        "runs": [],
    }

    for min_count in min_counts:
        aggregated: dict[tuple[str, str], list[str]] = {}
        for key, samples in grouped.items():
            if key[1] != args.relation:
                continue
            aggregated[key] = aggregate_samples(args.relation, samples, None, min_count)
        for mode in modes:
            rows = deepcopy(baseline_rows)
            changes: list[dict[str, Any]] = []
            for row in rows:
                if row.get("Relation") != args.relation:
                    continue
                key = (row["SubjectEntity"], row["Relation"])
                old = canonical_objects(row)
                new_component = aggregated.get(key, [])
                new = choose(old, new_component, mode)
                if new != old:
                    row["ObjectEntities"] = new
                    changes.append(
                        {
                            "SubjectEntity": row["SubjectEntity"],
                            "Relation": row["Relation"],
                            "old": "|".join(old),
                            "component": "|".join(new_component),
                            "new": "|".join(new),
                        }
                    )
            stem = f"{args.relation}_min{min_count}_{mode}"
            output = args.output_dir / f"{stem}.jsonl"
            write_jsonl(output, rows)
            summary = evaluate_predictions(rows, gold_rows)
            summary_path = output.with_suffix(".summary.json")
            changes_path = output.with_suffix(".changes.tsv")
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            write_tsv(changes_path, changes, ["SubjectEntity", "Relation", "old", "component", "new"])
            report["runs"].append(
                {
                    "name": stem,
                    "min_count": min_count,
                    "mode": mode,
                    "changed_rows": len(changes),
                    "output": str(output),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "relation_f1": summary[args.relation]["macro-f1"],
                    "relation_p": summary[args.relation]["macro-p"],
                    "relation_r": summary[args.relation]["macro-r"],
                    "sha256": sha256(output),
                    "summary_sha256": sha256(summary_path),
                    "changes_sha256": sha256(changes_path),
                }
            )

    report["runs"].sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)
    report_path = args.output_dir / "numeric_response_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:10]}, indent=2))


if __name__ == "__main__":
    main()
