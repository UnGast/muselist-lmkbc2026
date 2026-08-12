#!/usr/bin/env python3
"""Cross-fit numeric support-count policy selection.

This is the fold-transfer companion to numeric_support_count_sweep.py. It
selects tolerance/min-source/min-total/mode on training folds only, then applies
that selected policy to the held-out fold.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from compare_candidate_robustness import stable_fold
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, evaluate_predictions, parse_float, read_jsonl, write_jsonl
from numeric_support_count_sweep import near, numeric_values, parse_label_path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def filter_rows(rows: list[dict[str, Any]], keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
    return [row for row in rows if row_key(row) in keys]


def source_values(sources: list[tuple[str, Path]], relation: str) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for label, path in sources:
        for row in read_jsonl(path):
            if row.get("Relation") != relation:
                continue
            out[row["SubjectEntity"]][label].extend(numeric_values(row.get("raw", "")))
    return out


def apply_policy(
    rows0: list[dict[str, Any]],
    relation: str,
    values_by_subject: dict[str, dict[str, list[float]]],
    *,
    tolerance: float,
    min_sources: int,
    min_total: int,
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(rows0)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("Relation") != relation:
            continue
        old = canonical_objects(row)
        kept: list[str] = []
        support_detail: list[dict[str, Any]] = []
        for item in old:
            value = parse_float(item)
            if value is None:
                continue
            source_hits = 0
            total_hits = 0
            for label, values in values_by_subject.get(row["SubjectEntity"], {}).items():
                hits = sum(1 for other in values if near(value, other, tolerance))
                if hits:
                    source_hits += 1
                    total_hits += hits
                    support_detail.append({"value": item, "source": label, "hits": hits})
            if source_hits >= min_sources and total_hits >= min_total:
                kept.append(item)
        if mode == "fallback_original" and not kept:
            kept = old
        if kept != old:
            row["ObjectEntities"] = kept
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "old": old,
                    "new": kept,
                    "tolerance": tolerance,
                    "min_sources": min_sources,
                    "min_total": min_total,
                    "mode": mode,
                    "support_detail": support_detail,
                }
            )
    return rows, changes


def relation_f1(rows: list[dict[str, Any]], gold: list[dict[str, Any]], relation: str) -> float:
    return evaluate_matching_predictions(rows, gold)[relation]["macro-f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--source", type=parse_label_path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.33, 0.5, 0.75, 1.0])
    parser.add_argument("--min-sources", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--min-total-max", type=int, default=15)
    parser.add_argument("--modes", nargs="+", default=["fallback_original", "keep_empty"])
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    rows = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    values_by_subject = source_values(args.source, args.relation)
    keys = sorted({row_key(row) for row in rows if row.get("Relation") == args.relation})
    gold_by_key = {row_key(row): row for row in gold}
    baseline_summary = evaluate_predictions(rows, gold)

    policies = []
    for tolerance in args.tolerances:
        for min_sources in args.min_sources:
            for min_total in range(1, args.min_total_max + 1):
                for mode in args.modes:
                    candidate, changes = apply_policy(
                        rows,
                        args.relation,
                        values_by_subject,
                        tolerance=tolerance,
                        min_sources=min_sources,
                        min_total=min_total,
                        mode=mode,
                    )
                    summary = evaluate_predictions(candidate, gold)
                    policies.append(
                        {
                            "tolerance": tolerance,
                            "min_sources": min_sources,
                            "min_total": min_total,
                            "mode": mode,
                            "changed_rows": len(changes),
                            "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                            "relation_f1": summary[args.relation]["macro-f1"],
                        }
                    )

    heldout_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    heldout_changes_all: list[dict[str, Any]] = []
    fold_report = []
    for fold in range(args.folds):
        heldout_keys = {key for key in keys if stable_fold(gold_by_key[key], args.folds) == fold}
        train_keys = set(keys) - heldout_keys
        train_gold = filter_rows(gold, train_keys)
        heldout_gold = filter_rows(gold, heldout_keys)
        best_policy = None
        best_train_f1 = -1.0
        for policy in policies:
            candidate, _ = apply_policy(
                rows,
                args.relation,
                values_by_subject,
                tolerance=policy["tolerance"],
                min_sources=policy["min_sources"],
                min_total=policy["min_total"],
                mode=policy["mode"],
            )
            train_f1 = relation_f1(filter_rows(candidate, train_keys), train_gold, args.relation)
            tie_break = (policy["changed_rows"] == 0, -policy["changed_rows"])
            best_tie_break = (best_policy and best_policy["changed_rows"] == 0, -(best_policy["changed_rows"] if best_policy else 0))
            if train_f1 > best_train_f1 or (train_f1 == best_train_f1 and tie_break > best_tie_break):
                best_train_f1 = train_f1
                best_policy = policy
        assert best_policy is not None
        candidate, changes = apply_policy(
            rows,
            args.relation,
            values_by_subject,
            tolerance=best_policy["tolerance"],
            min_sources=best_policy["min_sources"],
            min_total=best_policy["min_total"],
            mode=best_policy["mode"],
        )
        heldout_rows = filter_rows(candidate, heldout_keys)
        heldout_before = filter_rows(rows, heldout_keys)
        for row in heldout_rows:
            heldout_by_key[row_key(row)] = row
        heldout_changes = [change for change in changes if (change["SubjectEntity"], change["Relation"]) in heldout_keys]
        heldout_changes_all.extend({**change, "fold": fold} for change in heldout_changes)
        fold_report.append(
            {
                "fold": fold,
                "chosen": best_policy,
                "train_relation_f1": best_train_f1,
                "heldout_before_relation_f1": relation_f1(heldout_before, heldout_gold, args.relation),
                "heldout_after_relation_f1": relation_f1(heldout_rows, heldout_gold, args.relation),
                "heldout_changed_rows": len(heldout_changes),
                "heldout_rows": len(heldout_rows),
            }
        )

    crossfit_rows = []
    for row in rows:
        if row.get("Relation") == args.relation:
            crossfit_rows.append(heldout_by_key[row_key(row)])
        else:
            crossfit_rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output.with_suffix(".predictions.jsonl")
    summary_path = args.output.with_suffix(".summary.json")
    changes_path = args.output.with_suffix(".changes.json")
    write_jsonl(predictions_path, crossfit_rows)
    crossfit_summary = evaluate_predictions(crossfit_rows, gold)
    summary_path.write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    changes_path.write_text(json.dumps(heldout_changes_all, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    report = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "relation": args.relation,
        "sources": [{"label": label, "path": str(path), "sha256": sha256(path)} for label, path in args.source],
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": baseline_summary[args.relation]["macro-f1"],
        "policy_count": len(policies),
        "policies": sorted(policies, key=lambda item: (item["macro_f1"], item["relation_f1"], -item["changed_rows"]), reverse=True),
        "fold_report": fold_report,
        "crossfit_predictions": str(predictions_path),
        "crossfit_predictions_sha256": sha256(predictions_path),
        "crossfit_summary": str(summary_path),
        "crossfit_summary_sha256": sha256(summary_path),
        "crossfit_changes": str(changes_path),
        "crossfit_changes_sha256": sha256(changes_path),
        "crossfit_macro_f1": crossfit_summary["*** All Relations ***"]["macro-f1"],
        "crossfit_relation_f1": crossfit_summary[args.relation]["macro-f1"],
        "crossfit_changed_rows": len(heldout_changes_all),
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "report": str(args.output),
                "report_sha256": sha256(args.output),
                "predictions": str(predictions_path),
                "predictions_sha256": report["crossfit_predictions_sha256"],
                "baseline_macro_f1": report["baseline_macro_f1"],
                "baseline_relation_f1": report["baseline_relation_f1"],
                "crossfit_macro_f1": report["crossfit_macro_f1"],
                "crossfit_relation_f1": report["crossfit_relation_f1"],
                "crossfit_changed_rows": report["crossfit_changed_rows"],
                "top_policy": report["policies"][0],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
