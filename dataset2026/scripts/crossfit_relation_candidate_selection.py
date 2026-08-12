#!/usr/bin/env python3
"""Cross-fit relation component selection over saved prediction files.

This tests whether choosing among saved full-coverage relation candidates can
generalize across validation folds. The row oracle is non-candidate because it
uses validation labels per row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from compare_candidate_robustness import stable_fold
from lmkbc_utils import evaluate_matching_predictions, format_score_table, load_official_evaluator, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relation", required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--glob", action="append", default=[])
    parser.add_argument("--exclude", action="append", default=[], help="Skip candidate paths containing this substring.")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def key(row: dict) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def relation_index(rows: list[dict], relation: str) -> dict[tuple[str, str], dict]:
    return {
        key(row): row
        for row in rows
        if row.get("Relation") == relation and "SubjectEntity" in row and "ObjectEntities" in row
    }


def average_row_f1(row_scores: dict[tuple[str, str], float], keys: list[tuple[str, str]]) -> float:
    if not keys:
        return 0.0
    return sum(row_scores[k] for k in keys) / len(keys)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_rows = read_jsonl(args.baseline)
    all_gold_rows = read_jsonl(args.gold)
    gold_rows = [row for row in all_gold_rows if row["Relation"] == args.relation]
    gold_by_key = {key(row): row for row in gold_rows}
    relation_keys = [key(row) for row in gold_rows]

    paths = {args.baseline}
    for pattern in args.glob:
        paths.update(Path().glob(pattern))

    candidates: dict[str, dict[tuple[str, str], dict]] = {}
    skipped = []
    for path in sorted(paths):
        if path.suffix != ".jsonl" or not path.exists():
            continue
        if any(pattern in str(path) for pattern in args.exclude):
            skipped.append({"path": str(path), "reason": "excluded by substring"})
            continue
        try:
            rows = read_jsonl(path)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"path": str(path), "reason": repr(exc)})
            continue
        idx = relation_index(rows, args.relation)
        if not all(k in idx for k in relation_keys):
            skipped.append({"path": str(path), "reason": f"{args.relation} rows {len(idx)}; not full coverage"})
            continue
        candidates[str(path)] = {k: idx[k] for k in relation_keys}

    if not candidates:
        raise SystemExit(f"No full-coverage candidates found for {args.relation}.")

    evaluator = load_official_evaluator()
    row_scores_by_label: dict[str, dict[tuple[str, str], float]] = {}
    for label, idx in candidates.items():
        scores = evaluator.evaluate_per_sr_pair(
            [idx[k] for k in relation_keys],
            [gold_by_key[k] for k in relation_keys],
            evaluator.RELATION_TYPE,
        )
        row_scores_by_label[label] = {
            (score["SubjectEntity"], score["Relation"]): score["f1"]
            for score in scores
        }

    full_scores = []
    for label, idx in candidates.items():
        full_scores.append(
            {
                "label": label,
                "relation_f1": average_row_f1(row_scores_by_label[label], relation_keys),
                "avg_preds": sum(len(idx[k]["ObjectEntities"]) for k in relation_keys) / len(relation_keys),
                "empty": sum(1 for k in relation_keys if not idx[k]["ObjectEntities"]),
            }
        )
    full_scores.sort(key=lambda row: row["relation_f1"], reverse=True)

    fold_choices = []
    crossfit_relation_rows = []
    for fold in range(args.folds):
        train_keys = [k for k in relation_keys if stable_fold(gold_by_key[k], args.folds) != fold]
        heldout_keys = [k for k in relation_keys if stable_fold(gold_by_key[k], args.folds) == fold]
        if not heldout_keys:
            fold_choices.append(
                {
                    "fold": fold,
                    "chosen": "",
                    "train_relation_f1": 0.0,
                    "heldout_relation_f1": 0.0,
                    "heldout_rows": 0,
                }
            )
            continue
        ranked = []
        for label, idx in candidates.items():
            ranked.append((average_row_f1(row_scores_by_label[label], train_keys), label))
        ranked.sort(reverse=True)
        chosen_score, chosen_label = ranked[0]
        fold_choices.append(
            {
                "fold": fold,
                "chosen": chosen_label,
                "train_relation_f1": chosen_score,
                "heldout_relation_f1": average_row_f1(row_scores_by_label[chosen_label], heldout_keys),
                "heldout_rows": len(heldout_keys),
            }
        )
        crossfit_relation_rows.extend(candidates[chosen_label][k] for k in heldout_keys)

    order = {k: i for i, k in enumerate(relation_keys)}
    crossfit_relation_rows.sort(key=lambda row: order[key(row)])
    crossfit_relation_f1 = evaluate_matching_predictions(crossfit_relation_rows, gold_rows)[args.relation]["macro-f1"]

    oracle_relation_rows = []
    oracle_row_choices = []
    for k in relation_keys:
        row_scores = []
        for label, idx in candidates.items():
            row_scores.append((row_scores_by_label[label][k], label))
        row_scores.sort(reverse=True)
        best_f1, best_label = row_scores[0]
        oracle_relation_rows.append(candidates[best_label][k])
        oracle_row_choices.append({"subject": k[0], "chosen": best_label, "row_f1": best_f1})

    oracle_relation_f1 = evaluate_matching_predictions(oracle_relation_rows, gold_rows)[args.relation]["macro-f1"]
    crossfit_by_key = {key(row): row for row in crossfit_relation_rows}
    oracle_by_key = {key(row): row for row in oracle_relation_rows}
    crossfit_full = [crossfit_by_key[key(row)] if row["Relation"] == args.relation else row for row in baseline_rows]
    oracle_full = [oracle_by_key[key(row)] if row["Relation"] == args.relation else row for row in baseline_rows]

    prefix = args.relation
    crossfit_path = args.output_dir / f"{prefix}_crossfit_candidate_selection.jsonl"
    oracle_path = args.output_dir / f"{prefix}_row_oracle_non_candidate.jsonl"
    write_jsonl(crossfit_path, crossfit_full)
    write_jsonl(oracle_path, oracle_full)
    crossfit_summary = evaluate_matching_predictions(crossfit_full, all_gold_rows)
    oracle_summary = evaluate_matching_predictions(oracle_full, all_gold_rows)
    crossfit_path.with_suffix(".summary.json").write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False) + "\n")
    oracle_path.with_suffix(".summary.json").write_text(json.dumps(oracle_summary, indent=2, ensure_ascii=False) + "\n")

    report = {
        "relation": args.relation,
        "baseline": str(args.baseline),
        "candidate_count": len(candidates),
        "skipped": skipped,
        "full_scores_top30": full_scores[:30],
        "fold_choices": fold_choices,
        "crossfit_relation_f1": crossfit_relation_f1,
        "oracle_relation_f1": oracle_relation_f1,
        "crossfit_path": str(crossfit_path),
        "crossfit_sha256": hashlib.sha256(crossfit_path.read_bytes()).hexdigest(),
        "oracle_path": str(oracle_path),
        "oracle_sha256": hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
        "oracle_row_choices": oracle_row_choices,
        "crossfit_summary": crossfit_summary,
        "oracle_summary": oracle_summary,
    }
    report_path = args.output_dir / f"{prefix}_crossfit_candidate_selection_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print("Top full candidates:")
    for row in full_scores[:15]:
        print(f"{row['relation_f1']:.10f} avg={row['avg_preds']:.2f} empty={row['empty']:3d} {row['label']}")
    print("Fold choices:")
    for row in fold_choices:
        print(
            f"fold={row['fold']} train={row['train_relation_f1']:.10f} "
            f"heldout={row['heldout_relation_f1']:.10f} {row['chosen']}"
        )
    print("Cross-fit full summary:")
    print(format_score_table(crossfit_summary))
    print("Oracle full summary, non-candidate:")
    print(format_score_table(oracle_summary))
    print(f"Wrote {crossfit_path} sha={report['crossfit_sha256']}")
    print(f"Wrote {oracle_path} sha={report['oracle_sha256']}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
