#!/usr/bin/env python3
"""Evaluate fixed death-year evidence aggregation policies."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from import_award_year_anchored import parse_json
from import_responses_final_json import raw_content
from lmkbc_utils import (
    canonical_objects,
    evaluate_matching_predictions,
    normalize_string,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


RELATION = "personHasCityOfDeath"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(raw: str) -> list[str]:
    value = parse_json(raw)
    deceased = value.get("deceased")
    if deceased not in (True, "true", "yes", "deceased"):
        return []
    year = value.get("death_year")
    if isinstance(year, str) and year.isdigit():
        year = int(year)
    city = value.get("death_city")
    if not isinstance(year, int) or not 1000 <= year <= 2026:
        return []
    if not isinstance(city, str) or not normalize_string(city):
        return []
    return [city.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    grouped: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(dict)
    for row in read_jsonl(args.responses):
        key = str(row["SubjectEntity"]), str(row["Relation"])
        frame = str(row["frame"])
        if frame in grouped[key]:
            raise SystemExit(f"Duplicate frame {frame} for {key}")
        grouped[key][frame] = extract(raw_content(row))
    frames = sorted({frame for by_frame in grouped.values() for frame in by_frame})
    if any(set(by_frame) != set(frames) for by_frame in grouped.values()):
        raise SystemExit("Incomplete frame coverage")

    gold = read_jsonl(args.gold)
    base = {
        (str(row["SubjectEntity"]), str(row["Relation"])): canonical_objects(row)
        for row in read_jsonl(args.base)
    }
    policies: dict[str, list[dict[str, Any]]] = defaultdict(list)
    diagnostics = []
    for key in sorted(grouped):
        by_frame = grouped[key]
        counts: Counter[str] = Counter()
        display: dict[str, str] = {}
        for values in by_frame.values():
            for item in values:
                normalized = normalize_string(item)
                counts[normalized] += 1
                display.setdefault(normalized, item)
        unions = {
            threshold: [display[name] for name, count in counts.most_common() if count >= threshold]
            for threshold in (1, 2, 3)
        }
        base_values = base.get(key, [])
        metadata = {"SubjectEntity": key[0], "Relation": key[1]}
        for frame in frames:
            policies[f"frame_{frame}"].append(prediction_row(metadata, by_frame[frame]))
        for threshold in (1, 2, 3):
            evidence = unions[threshold]
            policies[f"evidence_support{threshold}"].append(prediction_row(metadata, evidence))
            policies[f"base_union_support{threshold}"].append(
                prediction_row(metadata, base_values + evidence)
            )
            policies[f"base_empty_fallback_support{threshold}"].append(
                prediction_row(metadata, base_values if base_values else evidence)
            )
            policies[f"evidence_replace_support{threshold}"].append(
                prediction_row(metadata, evidence if evidence else base_values)
            )
        policies["base"].append(prediction_row(metadata, base_values))
        diagnostics.append({
            "SubjectEntity": key[0],
            "base": base_values,
            "frames": by_frame,
            "support": {str(k): v for k, v in unions.items()},
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "base": str(args.base),
        "base_sha256": sha256(args.base),
        "subject_count": len(grouped),
        "frames": frames,
        "policies": {},
    }
    for name, predictions in sorted(policies.items()):
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, predictions)
        score = evaluate_matching_predictions(predictions, gold)[RELATION]
        report["policies"][name] = {
            "macro_f1": score["macro-f1"],
            "macro_precision": score["macro-p"],
            "macro_recall": score["macro-r"],
            "empty_predictions": score["#empty preds"],
            "predictions": str(path),
            "predictions_sha256": sha256(path),
        }
    (args.output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
