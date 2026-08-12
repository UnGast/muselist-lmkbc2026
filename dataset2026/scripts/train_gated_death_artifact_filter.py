#!/usr/bin/env python3
"""Train-gated artifact filtering for death-city components.

The selector uses released-train labels only to choose a label-free string
artifact filter. The selected filter is then applied unchanged to validation
and merged with fallback-empty into a supplied validation baseline.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, evaluate_predictions, read_jsonl, write_jsonl


TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
RELATION = "personHasCityOfDeath"


def sha256(path: Path) -> str:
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
    if set(value_tokens) <= set(subject_tokens):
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


def dedupe(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = str(value).strip()
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def filter_component(rows: list[dict[str, Any]], setting: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    counts: Counter[str] = Counter()
    for row in rows:
        if row.get("Relation") == RELATION:
            counts.update(str(value).strip() for value in canonical_objects(row))

    out = copy.deepcopy(rows)
    changes: list[dict[str, Any]] = []
    for row in out:
        if row.get("Relation") != RELATION:
            continue
        old = [str(value).strip() for value in canonical_objects(row)]
        kept: list[str] = []
        dropped: list[dict[str, Any]] = []
        for value in old:
            reasons = artifact_reasons(row["SubjectEntity"], value, counts, setting["frequency_threshold"])
            active = [
                reason
                for reason in reasons
                if (setting["drop_subject_like"] or reason != "subject_like")
                and (setting["drop_json"] or reason not in {"json_fragment", "explanation_fragment"})
                and (setting["drop_placeholder_city"] or reason != "placeholder_city")
                and (setting["frequency_threshold"] is not None or reason != "high_frequency")
            ]
            if active:
                dropped.append({"value": value, "reasons": active})
            else:
                kept.append(value)
        kept = dedupe(kept)
        if kept != old:
            row["ObjectEntities"] = kept
            changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "new": kept, "dropped": dropped})
    return out, changes


def component_score(rows: list[dict[str, Any]], gold_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rel_rows = [row for row in rows if row.get("Relation") == RELATION]
    summary = evaluate_matching_predictions(rel_rows, gold_rows)
    rel = summary[RELATION]
    return {
        "f1": rel["macro-f1"],
        "precision": rel["macro-p"],
        "recall": rel["macro-r"],
        "empty_predictions": rel["#empty preds"],
        "nonempty_rows": sum(1 for row in rel_rows if canonical_objects(row)),
    }


def merge_fallback_empty(baseline_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    component_by_key = {(row["SubjectEntity"], row["Relation"]): canonical_objects(row) for row in component_rows}
    out = copy.deepcopy(baseline_rows)
    changes: list[dict[str, Any]] = []
    for row in out:
        if row.get("Relation") != RELATION:
            continue
        old = canonical_objects(row)
        component = component_by_key.get((row["SubjectEntity"], RELATION), [])
        if old or not component:
            continue
        row["ObjectEntities"] = component
        changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "component": component, "new": component})
    return out, changes


def settings_grid() -> list[dict[str, Any]]:
    return [
        {
            "drop_subject_like": drop_subject_like,
            "drop_json": drop_json,
            "drop_placeholder_city": drop_placeholder_city,
            "frequency_threshold": frequency_threshold,
        }
        for drop_subject_like in [False, True]
        for drop_json in [False, True]
        for drop_placeholder_city in [False, True]
        for frequency_threshold in [None, 2, 3, 5, 8, 10]
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-component", type=Path, required=True)
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-component", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--min-train-precision", type=float, default=0.88)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    train_component = read_jsonl(args.train_component)
    train_gold = read_jsonl(args.train_gold)
    val_component = read_jsonl(args.val_component)
    baseline_rows = read_jsonl(args.baseline)
    val_gold = read_jsonl(args.val_gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_trials: list[dict[str, Any]] = []
    for setting in settings_grid():
        filtered_train, train_filter_changes = filter_component(train_component, setting)
        score = component_score(filtered_train, train_gold)
        train_trials.append({"setting": setting, "filter_changed_rows": len(train_filter_changes), **score})

    eligible = [
        trial
        for trial in train_trials
        if trial["nonempty_rows"] > 0 and trial["precision"] >= args.min_train_precision
    ]
    selected = max(eligible, key=lambda row: (row["f1"], row["precision"], row["recall"], -row["filter_changed_rows"])) if eligible else None

    validation: dict[str, Any] | None = None
    if selected is not None:
        filtered_val, val_filter_changes = filter_component(val_component, selected["setting"])
        filtered_val_path = args.output_dir / "selected_filtered_val_component.jsonl"
        write_jsonl(filtered_val_path, filtered_val)
        candidate_rows, merge_changes = merge_fallback_empty(baseline_rows, filtered_val)
        candidate_path = args.output_dir / "selected_fallback_empty.jsonl"
        summary_path = args.output_dir / "selected_fallback_empty.summary.json"
        changes_path = args.output_dir / "selected_fallback_empty.changes.json"
        write_jsonl(candidate_path, candidate_rows)
        summary = evaluate_predictions(candidate_rows, val_gold)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        changes_path.write_text(json.dumps(merge_changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        validation = {
            "filtered_val_component": str(filtered_val_path),
            "filtered_val_component_sha256": sha256(filtered_val_path),
            "val_filter_changed_rows": len(val_filter_changes),
            "candidate": str(candidate_path),
            "candidate_sha256": sha256(candidate_path),
            "summary": str(summary_path),
            "summary_sha256": sha256(summary_path),
            "changes": str(changes_path),
            "changes_sha256": sha256(changes_path),
            "merge_changed_rows": len(merge_changes),
            "macro_f1": summary["*** All Relations ***"]["macro-f1"],
            "death_f1": summary[RELATION]["macro-f1"],
            "death_p": summary[RELATION]["macro-p"],
            "death_r": summary[RELATION]["macro-r"],
        }

    report = {
        "train_component": str(args.train_component),
        "train_component_sha256": sha256(args.train_component),
        "val_component": str(args.val_component),
        "val_component_sha256": sha256(args.val_component),
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "min_train_precision": args.min_train_precision,
        "selection_rule": "Choose highest train F1 among label-free artifact-filter settings with non-empty predictions and train precision >= min_train_precision, then apply fixed setting to validation fallback_empty.",
        "train_trials": sorted(train_trials, key=lambda row: (row["f1"], row["precision"], row["recall"]), reverse=True),
        "selected": selected,
        "validation": validation,
        "decision_hint": "reject/no validation application" if selected is None else "inspect fixed validation merge",
    }
    report_path = args.output_dir / "train_gated_death_artifact_filter_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "selected": selected, "validation": validation}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
