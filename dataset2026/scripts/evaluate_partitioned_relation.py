#!/usr/bin/env python3
"""Evaluate fixed union/support policies over disjoint relation probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    evaluate_matching_predictions,
    normalize_string,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--relation", choices=["hasCapacity", "personHasCityOfDeath"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    grouped: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    for row in read_jsonl(args.responses):
        if row.get("Relation") != args.relation:
            continue
        segment = final_answer_segment(raw_content(row))
        values = parse_object_list(segment)
        if args.relation == "hasCapacity" and not values:
            values = parse_numeric_candidates(segment)
        grouped[(str(row["SubjectEntity"]), str(row["Relation"]))].append(values)
    base = {(str(r["SubjectEntity"]), str(r["Relation"])): list(r.get("ObjectEntities", [])) for r in read_jsonl(args.base)}
    policies: dict[str, list[dict]] = defaultdict(list)
    diagnostics = []
    for key, frames in sorted(grouped.items()):
        counts: Counter[str] = Counter()
        display: dict[str, str] = {}
        for values in frames:
            for value in values:
                text = str(value).strip().replace(",", "") if args.relation == "hasCapacity" else str(value).strip()
                if args.relation == "hasCapacity" and not text.isdigit():
                    continue
                norm = normalize_string(text)
                if norm:
                    counts[norm] += 1
                    display.setdefault(norm, text)
        union = [display[name] for name, _ in counts.most_common()]
        support2 = [display[name] for name, count in counts.most_common() if count >= 2]
        current = base.get(key, [])
        meta = {"SubjectEntity": key[0], "Relation": key[1]}
        variants = {
            "partition_union": union,
            "partition_support2": support2,
            "base": current,
            "base_plus_partition_union": current + union,
            "base_empty_fallback_union": current if current else union,
            "partition_replace_when_nonempty": union if union else current,
        }
        for name, values in variants.items():
            policies[name].append(prediction_row(meta, values))
        diagnostics.append({"SubjectEntity": key[0], "frames": frames, "union": union, "base": current})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"responses": str(args.responses), "responses_sha256": sha256(args.responses), "relation": args.relation, "policies": {}}
    for name, rows in sorted(policies.items()):
        path = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(path, rows)
        score = evaluate_matching_predictions(rows, read_jsonl(args.gold))[args.relation]
        report["policies"][name] = {"macro_f1": score["macro-f1"], "macro_precision": score["macro-p"], "macro_recall": score["macro-r"], "empty_predictions": score["#empty preds"], "predictions": str(path), "predictions_sha256": sha256(path)}
    (args.output_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n")
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
