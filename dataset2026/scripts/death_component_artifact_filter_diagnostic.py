#!/usr/bin/env python3
"""Filter obvious artifacts from death-city component predictions and evaluate policies."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_predictions, read_jsonl, write_jsonl


TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm_tokens(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(text)]


def compact(text: str) -> str:
    return re.sub(r"\W+", "", text, flags=re.UNICODE).casefold()


def is_subject_like(subject: str, value: str) -> bool:
    value_tokens = norm_tokens(value)
    subject_tokens = norm_tokens(subject)
    if not value_tokens or not subject_tokens:
        return False
    subject_set = set(subject_tokens)
    value_set = set(value_tokens)
    if value_set <= subject_set:
        return True
    value_compact = compact(value)
    subject_compact = compact(subject)
    return bool(value_compact and (value_compact in subject_compact or subject_compact in value_compact))


def artifact_reasons(subject: str, value: str, counts: Counter[str], frequency_threshold: int | None) -> list[str]:
    text = str(value).strip()
    reasons: list[str] = []
    if not text:
        reasons.append("empty")
    if any(char in text for char in "{}[]\""):
        reasons.append("json_fragment")
    if re.search(r"\bdied\b|\bObjectEntities\b", text, flags=re.IGNORECASE):
        reasons.append("explanation_fragment")
    if re.search(r"\b[A-Za-z]+City\b", text):
        reasons.append("placeholder_city")
    if is_subject_like(subject, text):
        reasons.append("subject_like")
    if frequency_threshold is not None and counts[text] >= frequency_threshold:
        reasons.append("high_frequency")
    return reasons


def filter_component(
    rows: list[dict[str, Any]],
    *,
    drop_subject_like: bool,
    drop_json: bool,
    drop_placeholder_city: bool,
    frequency_threshold: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    counts: Counter[str] = Counter()
    for row in rows:
        if row.get("Relation") == "personHasCityOfDeath":
            for value in row.get("ObjectEntities", []):
                counts[str(value).strip()] += 1

    out = copy.deepcopy(rows)
    changes: list[dict[str, Any]] = []
    for row in out:
        if row.get("Relation") != "personHasCityOfDeath":
            continue
        old = [str(value).strip() for value in row.get("ObjectEntities", [])]
        kept: list[str] = []
        dropped: list[dict[str, Any]] = []
        for value in old:
            reasons = artifact_reasons(row["SubjectEntity"], value, counts, frequency_threshold)
            active_reasons = [
                reason
                for reason in reasons
                if (drop_subject_like or reason != "subject_like")
                and (drop_json or reason not in {"json_fragment", "explanation_fragment"})
                and (drop_placeholder_city or reason != "placeholder_city")
                and (frequency_threshold is not None or reason != "high_frequency")
            ]
            if active_reasons:
                dropped.append({"value": value, "reasons": active_reasons})
            else:
                kept.append(value)
        if kept != old:
            row["ObjectEntities"] = kept
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "old": old,
                    "new": kept,
                    "dropped": dropped,
                }
            )
    return out, changes


def merge_component(
    baseline_rows: list[dict[str, Any]],
    component_rows: list[dict[str, Any]],
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    component_by_key = {(row["SubjectEntity"], row["Relation"]): row for row in component_rows}
    out = copy.deepcopy(baseline_rows)
    changes: list[dict[str, Any]] = []
    for row in out:
        if row.get("Relation") != "personHasCityOfDeath":
            continue
        old = [str(value) for value in row.get("ObjectEntities", [])]
        component = [
            str(value)
            for value in component_by_key.get((row["SubjectEntity"], row["Relation"]), {}).get("ObjectEntities", [])
        ]
        if mode == "fallback_empty":
            new = old if old else component
        elif mode == "union":
            new = old + [value for value in component if value not in old]
        elif mode == "replace_covered":
            new = component
        elif mode == "intersection":
            new = [value for value in old if value in set(component)]
        else:
            raise ValueError(mode)
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": row["Relation"],
                    "mode": mode,
                    "old": old,
                    "component": component,
                    "new": new,
                }
            )
    return out, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--component", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    component_rows = read_jsonl(args.component)
    gold_rows = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    settings = []
    for drop_subject_like in [False, True]:
        for drop_json in [False, True]:
            for drop_placeholder_city in [False, True]:
                for frequency_threshold in [None, 2, 3, 5, 8, 10]:
                    settings.append(
                        {
                            "drop_subject_like": drop_subject_like,
                            "drop_json": drop_json,
                            "drop_placeholder_city": drop_placeholder_city,
                            "frequency_threshold": frequency_threshold,
                        }
                    )

    results = []
    best = None
    for setting in settings:
        filtered_component, filter_changes = filter_component(component_rows, **setting)
        component_name = (
            f"component_subject{int(setting['drop_subject_like'])}_json{int(setting['drop_json'])}"
            f"_city{int(setting['drop_placeholder_city'])}_freq{setting['frequency_threshold'] or 'none'}"
        )
        component_path = args.output_dir / f"{component_name}.jsonl"
        write_jsonl(component_path, filtered_component)
        for mode in ["fallback_empty", "union", "replace_covered", "intersection"]:
            merged_rows, merge_changes = merge_component(baseline_rows, filtered_component, mode)
            summary = evaluate_predictions(merged_rows, gold_rows)
            result = {
                "setting": setting,
                "mode": mode,
                "component": str(component_path),
                "filter_changed_rows": len(filter_changes),
                "merge_changed_rows": len(merge_changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "death_f1": summary["personHasCityOfDeath"]["macro-f1"],
                "death_p": summary["personHasCityOfDeath"]["macro-p"],
                "death_r": summary["personHasCityOfDeath"]["macro-r"],
            }
            results.append(result)
            if best is None or result["macro_f1"] > best["result"]["macro_f1"]:
                candidate_name = f"{component_name}_{mode}"
                candidate_path = args.output_dir / f"{candidate_name}.jsonl"
                summary_path = args.output_dir / f"{candidate_name}.summary.json"
                changes_path = args.output_dir / f"{candidate_name}.changes.json"
                write_jsonl(candidate_path, merged_rows)
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
                changes_path.write_text(json.dumps(merge_changes, indent=2, ensure_ascii=False) + "\n")
                filter_changes_path = args.output_dir / f"{component_name}.filter_changes.json"
                filter_changes_path.write_text(json.dumps(filter_changes, indent=2, ensure_ascii=False) + "\n")
                best = {
                    "result": result,
                    "candidate": str(candidate_path),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "filter_changes": str(filter_changes_path),
                }

    report = {
        "baseline": str(args.baseline),
        "component": str(args.component),
        "gold": str(args.gold),
        "hypothesis": "Obvious death-city component artifacts can be filtered using label-free string tests before merging.",
        "best": best,
        "results": sorted(results, key=lambda row: row["macro_f1"], reverse=True),
    }
    report_path = args.output_dir / "death_component_artifact_filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "report_sha256": file_sha(report_path),
                "best": best,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
