#!/usr/bin/env python3
"""Evaluate fixed structured-evidence policies on released training rows."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_award_year_anchored import extract as extract_award
from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    canonical_objects, evaluate_matching_predictions, normalize_string, parse_float,
    prediction_row, read_jsonl, write_jsonl,
)


def parse_dict(raw: str) -> dict[str, Any]:
    text = final_answer_segment(raw)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            value = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def norm_union(*groups: list[str], numeric: bool = False) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in (item for group in groups for item in group):
        number = parse_float(value) if numeric else None
        key = f"{number:.12g}" if number is not None else normalize_string(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def score(rows: list[dict[str, Any]], gold: list[dict[str, Any]]) -> dict[str, Any]:
    return evaluate_matching_predictions(rows, gold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--direct-base", type=Path, required=True)
    parser.add_argument("--award-base", type=Path, required=True)
    parser.add_argument("--capacity-base", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gold = read_jsonl(args.gold)
    gold_by_key = {(str(r["SubjectEntity"]), str(r["Relation"])): r for r in gold}
    bases: dict[tuple[str, str], list[str]] = {}
    for path in (args.direct_base, args.award_base, args.capacity_base):
        for row in read_jsonl(path):
            bases[(str(row["SubjectEntity"]), str(row["Relation"]))] = canonical_objects(row)

    grouped: dict[tuple[str, str], list[tuple[str, dict[str, Any], str]]] = defaultdict(list)
    parsed_audit = []
    for row in read_jsonl(args.responses):
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        raw = raw_content(row)
        parsed = parse_dict(raw)
        grouped[key].append((str(row["frame"]), parsed, raw))
        parsed_audit.append({"request_id": row["request_id"], "SubjectEntity": key[0], "Relation": key[1], "frame": row["frame"], "parsed": parsed, "raw": raw})
    write_jsonl(args.output_dir / "parsed_responses.jsonl", parsed_audit)

    policy_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, samples in sorted(grouped.items()):
        subject, relation = key
        base = bases.get(key, [])
        if relation == "awardWonBy":
            frame_values = [extract_award(raw) for _, _, raw in samples]
            counts: Counter[str] = Counter()
            display: dict[str, str] = {}
            for values in frame_values:
                for value in values:
                    norm = normalize_string(value)
                    counts[norm] += 1
                    display.setdefault(norm, value)
            era_union = [display[norm] for norm, _ in counts.most_common()]
            era_support2 = [display[norm] for norm, count in counts.most_common() if count >= 2]
            variants = {
                "award_era_union": era_union,
                "award_era_support2": era_support2,
                "award_base_plus_era_union": norm_union(base, era_union),
                "award_base_plus_era_support2": norm_union(base, era_support2),
            }
        elif relation == "personHasCityOfDeath":
            frame_values = []
            for _, parsed, _ in samples:
                status = normalize_string(str(parsed.get("status", "")))
                city = parsed.get("death_city")
                frame_values.append([city.strip()] if status == "deceased" and isinstance(city, str) and city.strip() else [])
            counts = Counter(normalize_string(v) for values in frame_values for v in values)
            display = {normalize_string(v): v for values in frame_values for v in values}
            union = [display[norm] for norm, _ in counts.most_common()]
            support2 = [display[norm] for norm, count in counts.most_common() if count >= 2]
            variants = {
                "death_frame0": frame_values[0] if frame_values else [],
                "death_union": union, "death_support2": support2,
                "death_base_plus_union": norm_union(base, union),
                "death_base_fallback_union": base if base else union,
                "death_evidence_fallback_base": union if union else base,
            }
        else:
            benchmark, all_fields = [], []
            field_names = ("normal_capacity", "current_capacity", "original_capacity", "historical_maximum")
            for _, parsed, _ in samples:
                value = parsed.get("benchmark_candidate")
                if parse_float(value) is not None:
                    benchmark.append(str(value))
                for name in field_names:
                    value = parsed.get(name)
                    if parse_float(value) is not None:
                        all_fields.append(str(value))
            benchmark = norm_union(benchmark, numeric=True)
            all_fields = norm_union(all_fields, numeric=True)[:4]
            variants = {
                "capacity_benchmark_union": benchmark,
                "capacity_all_fields": all_fields,
                "capacity_base_plus_benchmark": norm_union(base, benchmark, numeric=True),
                "capacity_base_plus_all_fields": norm_union(base, all_fields, numeric=True),
                "capacity_evidence_fallback_base": benchmark[:1] if benchmark else base,
            }
        for name, values in variants.items():
            policy_rows[name].append(prediction_row({"SubjectEntity": subject, "Relation": relation}, values))

    report: dict[str, Any] = {"purpose": "Fixed train-only structured-evidence policy comparison.", "policies": {}}
    for name, rows in sorted(policy_rows.items()):
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        summary = score(rows, gold)
        report["policies"][name] = {"rows": len(rows), "summary": summary, "predictions": str(path)}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
