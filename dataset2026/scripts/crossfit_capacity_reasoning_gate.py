#!/usr/bin/env python3
"""Cross-fit simple gates for adding one capacity candidate from model reasoning."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from evaluate_capacity_reasoning_candidates import numeric_strings, reasoning_tail
from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import evaluate_matching_predictions, parse_float, parse_numeric_candidates, prediction_row, read_jsonl, write_jsonl


Feature = dict[str, float]


def features(row: dict[str, Any]) -> tuple[list[str], list[str], Feature]:
    final = parse_numeric_candidates(final_answer_segment(raw_content(row)))[:1]
    values = numeric_strings(reasoning_tail(str(row.get("reasoning") or "")))
    counts = Counter(values)
    final_key = f"{value:.12g}" if final and (value := parse_float(final[0])) is not None else ""
    alternatives = [value for value, _ in counts.most_common() if value != final_key]
    alt = alternatives[:1]
    final_value = float(final_key) if final_key else 0.0
    alt_value = float(alt[0]) if alt else 0.0
    text = reasoning_tail(str(row.get("reasoning") or "")).lower()
    return final, alt, {
        "final_support": float(counts.get(final_key, 0)),
        "alt_support": float(counts.get(alt[0], 0) if alt else 0),
        "distinct": float(len(counts)),
        "ratio": alt_value / final_value if final_value and alt_value else 0.0,
        "uncertainty": float(sum(text.count(term) for term in ("or ", "uncertain", "not sure", "alternative", "some sources", "variants"))),
    }


def rules() -> dict[str, Callable[[Feature], bool]]:
    result: dict[str, Callable[[Feature], bool]] = {"never": lambda _: False, "always": lambda f: f["alt_support"] > 0}
    for threshold in (2, 3, 4, 5):
        result[f"alt_support_ge_{threshold}"] = lambda f, t=threshold: f["alt_support"] >= t
    result["alt_gt_final"] = lambda f: f["alt_support"] > f["final_support"]
    result["alt_ge_final"] = lambda f: f["alt_support"] >= f["final_support"] and f["alt_support"] > 0
    for threshold in (1, 2, 3):
        result[f"final_support_le_{threshold}_alt_ge_2"] = lambda f, t=threshold: f["final_support"] <= t and f["alt_support"] >= 2
    for low, high in ((0.5, 2.0), (0.75, 1.34), (0.9, 1.12)):
        result[f"ratio_{low}_{high}_alt_ge_2"] = lambda f, lo=low, hi=high: lo <= f["ratio"] <= hi and f["alt_support"] >= 2
    for threshold in (2, 4, 6):
        result[f"uncertainty_ge_{threshold}_alt_ge_2"] = lambda f, t=threshold: f["uncertainty"] >= t and f["alt_support"] >= 2
    return result


def build(records: list[dict[str, Any]], rule: Callable[[Feature], bool]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        values = list(record["final"])
        if record["alt"] and rule(record["features"]):
            values += record["alt"]
        rows.append(prediction_row(record, values))
    return rows


def score(records: list[dict[str, Any]], gold: list[dict[str, Any]], rule: Callable[[Feature], bool]) -> float:
    return evaluate_matching_predictions(build(records, rule), gold)["hasCapacity"]["macro-f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for index, row in enumerate(r for r in read_jsonl(args.responses) if r.get("Relation") == "hasCapacity"):
        final, alt, values = features(row)
        records.append({"SubjectEntity": row["SubjectEntity"], "Relation": "hasCapacity", "index": index, "final": final, "alt": alt, "features": values})
    gold = read_jsonl(args.gold)
    candidates = rules()
    full_scores = {name: score(records, gold, rule) for name, rule in candidates.items()}

    crossfit_rows = []
    fold_selections = []
    for fold in range(args.folds):
        train = [record for record in records if record["index"] % args.folds != fold]
        heldout = [record for record in records if record["index"] % args.folds == fold]
        train_scores = {name: score(train, gold, rule) for name, rule in candidates.items()}
        selected = max(train_scores, key=lambda name: (train_scores[name], name == "never", name))
        crossfit_rows.extend(build(heldout, candidates[selected]))
        fold_selections.append({"fold": fold, "selected": selected, "train_f1": train_scores[selected], "heldout_rows": len(heldout)})

    crossfit_summary = evaluate_matching_predictions(crossfit_rows, gold)
    final_rule = max(full_scores, key=lambda name: (full_scores[name], name == "never", name))
    final_rows = build(records, candidates[final_rule])
    write_jsonl(args.output_dir / "crossfit.predictions.jsonl", crossfit_rows)
    write_jsonl(args.output_dir / "full_selected.predictions.jsonl", final_rows)
    report = {
        "purpose": "Five-fold train-only selection among predeclared deterministic reasoning gates.",
        "baseline_f1": full_scores["never"],
        "full_rule_scores": full_scores,
        "fold_selections": fold_selections,
        "crossfit": crossfit_summary,
        "full_selected_rule": final_rule,
        "full_selected_f1": full_scores[final_rule],
        "promotion_gate": "No validation unless cross-fit F1 is strictly above baseline.",
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
