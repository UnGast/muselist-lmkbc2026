#!/usr/bin/env python3
"""Test label-free numeric replacement by saved-artifact frequency support."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from compare_candidate_robustness import stable_fold
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_MARKERS = [
    ".pack.",
    ".responses.",
    ".source_rows.",
    "/raw.jsonl",
    "row_oracle",
    "crossfit",
    "oracle_non_candidate",
    "non_candidate",
    "valmax",
    "validation_selected",
    "numeric_crossfit_selection_clean",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def excluded(path: Path) -> bool:
    text = path.as_posix()
    return any(marker in text for marker in EXCLUDE_MARKERS)


def same_shape(rows: list[dict[str, Any]], baseline_keys: list[tuple[str, str]]) -> bool:
    return len(rows) == len(baseline_keys) and [row_key(row) for row in rows] == baseline_keys


def numeric_key(value: Any) -> str | None:
    parsed = parse_float(value)
    if parsed is None or parsed <= 0:
        return None
    return str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else f"{parsed:.8g}"


def display_value(value: Any) -> str:
    parsed = parse_float(value)
    if parsed is None:
        return str(value)
    return str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else f"{parsed:.8g}"


def count_sources(
    baseline_rows: list[dict[str, Any]],
    runs_dir: Path,
    relation: str,
) -> tuple[dict[tuple[str, str], Counter[str]], dict[tuple[tuple[str, str], str], str], dict[str, Any]]:
    baseline_keys = [row_key(row) for row in baseline_rows]
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    display: dict[tuple[tuple[str, str], str], str] = {}
    scanned = 0
    accepted = 0
    skipped: list[dict[str, Any]] = []
    for path in sorted(runs_dir.rglob("*.jsonl")):
        rel_path = path.relative_to(ROOT)
        if excluded(rel_path):
            skipped.append({"path": str(rel_path), "reason": "excluded marker"})
            continue
        try:
            rows = read_jsonl(path)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"path": str(rel_path), "reason": f"read error: {type(exc).__name__}"})
            continue
        scanned += 1
        if not same_shape(rows, baseline_keys):
            skipped.append({"path": str(rel_path), "reason": f"shape mismatch rows={len(rows)}"})
            continue
        accepted += 1
        for row in rows:
            if row.get("Relation") != relation:
                continue
            key = row_key(row)
            seen_in_source: set[str] = set()
            for value in canonical_objects(row):
                nk = numeric_key(value)
                if nk is None or nk in seen_in_source:
                    continue
                seen_in_source.add(nk)
                counts[key][nk] += 1
                display.setdefault((key, nk), display_value(value))
    report = {
        "runs_dir": str(runs_dir),
        "relation": relation,
        "scanned_jsonl": scanned,
        "accepted_fullrow_sources": accepted,
        "skipped_count": len(skipped),
        "skipped_sample": skipped[:50],
        "exclude_markers": EXCLUDE_MARKERS,
    }
    return counts, display, report


def candidate_for_row(
    row: dict[str, Any],
    counts: Counter[str],
    display: dict[tuple[tuple[str, str], str], str],
    min_alt_count: int,
    min_ratio: float,
    min_margin: int,
    max_current_count: int | None,
) -> tuple[str | None, dict[str, Any] | None]:
    key = row_key(row)
    current_keys = {nk for value in canonical_objects(row) if (nk := numeric_key(value)) is not None}
    if not current_keys or not counts:
        return None, None
    current_best = max((counts.get(nk, 0) for nk in current_keys), default=0)
    if max_current_count is not None and current_best > max_current_count:
        return None, None
    ranked = sorted(counts.items(), key=lambda item: (-item[1], display.get((key, item[0]), item[0])))
    for nk, count in ranked:
        if nk in current_keys:
            continue
        if count < min_alt_count:
            return None, None
        if count < current_best * min_ratio:
            return None, None
        if count - current_best < min_margin:
            return None, None
        value = display[(key, nk)]
        return value, {
            "candidate_key": nk,
            "candidate_value": value,
            "candidate_count": count,
            "current_keys": sorted(current_keys),
            "current_best_count": current_best,
        }
    return None, None


def apply_policy(
    rows0: list[dict[str, Any]],
    relation: str,
    counts_by_key: dict[tuple[str, str], Counter[str]],
    display: dict[tuple[tuple[str, str], str], str],
    *,
    min_alt_count: int,
    min_ratio: float,
    min_margin: int,
    max_current_count: int | None,
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(rows0)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row.get("Relation") != relation:
            continue
        old = canonical_objects(row)
        value, meta = candidate_for_row(
            row,
            counts_by_key.get(row_key(row), Counter()),
            display,
            min_alt_count,
            min_ratio,
            min_margin,
            max_current_count,
        )
        if value is None or meta is None:
            continue
        if mode == "replace_single":
            new = [value]
        elif mode == "append_single":
            new = old + [value] if value not in old else old
        else:
            raise ValueError(mode)
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": old,
                    "new": new,
                    "mode": mode,
                    **meta,
                }
            )
    return rows, changes


def filter_rows(rows: list[dict[str, Any]], keys: set[tuple[str, str]]) -> list[dict[str, Any]]:
    return [row for row in rows if row_key(row) in keys]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "api_smoke")
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-alt-counts", type=int, nargs="*", default=[5, 10, 20, 50, 100, 200, 500])
    parser.add_argument("--min-ratios", type=float, nargs="*", default=[1.25, 1.5, 2.0, 3.0, 5.0, 10.0])
    parser.add_argument("--min-margins", type=int, nargs="*", default=[1, 5, 10, 20, 50, 100])
    parser.add_argument("--max-current-counts", default="none,0,1,2,5,10,20,50,100")
    parser.add_argument("--modes", nargs="*", default=["replace_single"])
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    rows = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts_by_key, display, source_report = count_sources(rows, args.runs_dir, args.relation)
    baseline_summary = evaluate_predictions(rows, gold)
    max_current_counts: list[int | None] = []
    for item in args.max_current_counts.split(","):
        item = item.strip()
        max_current_counts.append(None if item in {"", "none", "None"} else int(item))

    policies = []
    for min_alt_count in args.min_alt_counts:
        for min_ratio in args.min_ratios:
            for min_margin in args.min_margins:
                for max_current_count in max_current_counts:
                    for mode in args.modes:
                        candidate, changes = apply_policy(
                            rows,
                            args.relation,
                            counts_by_key,
                            display,
                            min_alt_count=min_alt_count,
                            min_ratio=min_ratio,
                            min_margin=min_margin,
                            max_current_count=max_current_count,
                            mode=mode,
                        )
                        summary = evaluate_predictions(candidate, gold)
                        policies.append(
                            {
                                "min_alt_count": min_alt_count,
                                "min_ratio": min_ratio,
                                "min_margin": min_margin,
                                "max_current_count": max_current_count,
                                "mode": mode,
                                "changed_rows": len(changes),
                                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                                "relation_f1": summary[args.relation]["macro-f1"],
                            }
                        )

    keys = sorted({row_key(row) for row in rows if row.get("Relation") == args.relation})
    heldout_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    fold_report = []
    for fold in range(args.folds):
        heldout_keys = {key for key in keys if stable_fold({"SubjectEntity": key[0], "Relation": key[1]}, args.folds) == fold}
        train_keys = set(keys) - heldout_keys
        best = None
        best_score = -1.0
        for policy in policies:
            candidate, _ = apply_policy(
                rows,
                args.relation,
                counts_by_key,
                display,
                min_alt_count=policy["min_alt_count"],
                min_ratio=policy["min_ratio"],
                min_margin=policy["min_margin"],
                max_current_count=policy["max_current_count"],
                mode=policy["mode"],
            )
            score = evaluate_predictions(filter_rows(candidate, train_keys), filter_rows(gold, train_keys))[args.relation][
                "macro-f1"
            ]
            if score > best_score:
                best_score = score
                best = policy
        assert best is not None
        candidate, changes = apply_policy(
            rows,
            args.relation,
            counts_by_key,
            display,
            min_alt_count=best["min_alt_count"],
            min_ratio=best["min_ratio"],
            min_margin=best["min_margin"],
            max_current_count=best["max_current_count"],
            mode=best["mode"],
        )
        for row in filter_rows(candidate, heldout_keys):
            heldout_by_key[row_key(row)] = row
        fold_report.append(
            {
                "fold": fold,
                "chosen": best,
                "train_relation_f1": best_score,
                "heldout_relation_f1": evaluate_predictions(filter_rows(candidate, heldout_keys), filter_rows(gold, heldout_keys))[
                    args.relation
                ]["macro-f1"],
                "global_changed_rows_for_policy": len(changes),
                "heldout_rows": len(heldout_keys),
            }
        )

    crossfit_rows = []
    for row in rows:
        if row.get("Relation") == args.relation:
            crossfit_rows.append(heldout_by_key[row_key(row)])
        else:
            crossfit_rows.append(row)
    crossfit_path = args.output_dir / f"{args.relation}_frequency_replacement_crossfit.jsonl"
    crossfit_summary_path = crossfit_path.with_suffix(".summary.json")
    write_jsonl(crossfit_path, crossfit_rows)
    crossfit_summary = evaluate_predictions(crossfit_rows, gold)
    crossfit_summary_path.write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    best_policy = max(policies, key=lambda row: (row["macro_f1"], row["relation_f1"]))
    best_rows, best_changes = apply_policy(
        rows,
        args.relation,
        counts_by_key,
        display,
        min_alt_count=best_policy["min_alt_count"],
        min_ratio=best_policy["min_ratio"],
        min_margin=best_policy["min_margin"],
        max_current_count=best_policy["max_current_count"],
        mode=best_policy["mode"],
    )
    best_path = args.output_dir / f"{args.relation}_frequency_replacement_best_validation.jsonl"
    best_summary_path = best_path.with_suffix(".summary.json")
    best_changes_path = best_path.with_suffix(".changes.json")
    write_jsonl(best_path, best_rows)
    best_summary = evaluate_predictions(best_rows, gold)
    best_summary_path.write_text(json.dumps(best_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    best_changes_path.write_text(json.dumps(best_changes, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    report = {
        "goal": "label-free numeric replacement by saved-artifact frequency support",
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "gold": str(args.gold),
        "relation": args.relation,
        "source_report": source_report,
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relation_f1": baseline_summary[args.relation]["macro-f1"],
        "policies": sorted(policies, key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True),
        "best_validation": {
            "policy": best_policy,
            "output": str(best_path),
            "output_sha256": sha256(best_path),
            "summary": str(best_summary_path),
            "summary_sha256": sha256(best_summary_path),
            "changes": str(best_changes_path),
            "changes_sha256": sha256(best_changes_path),
            "changed_rows": len(best_changes),
        },
        "fold_report": fold_report,
        "crossfit_output": str(crossfit_path),
        "crossfit_output_sha256": sha256(crossfit_path),
        "crossfit_summary": str(crossfit_summary_path),
        "crossfit_summary_sha256": sha256(crossfit_summary_path),
        "crossfit_macro_f1": crossfit_summary["*** All Relations ***"]["macro-f1"],
        "crossfit_relation_f1": crossfit_summary[args.relation]["macro-f1"],
    }
    report_path = args.output_dir / f"{args.relation}_frequency_replacement_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "report_sha256": sha256(report_path),
                "best_validation": report["best_validation"],
                "crossfit_macro_f1": report["crossfit_macro_f1"],
                "crossfit_relation_f1": report["crossfit_relation_f1"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
