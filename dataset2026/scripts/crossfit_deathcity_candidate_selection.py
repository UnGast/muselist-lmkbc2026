#!/usr/bin/env python3
"""Cross-fit selection over saved death-city candidate files.

This is a diagnostic for whether saved death-city candidates contain a
generalizable selector signal. The row oracle is explicitly non-candidate
because it uses validation labels per row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from compare_candidate_robustness import stable_fold
from lmkbc_utils import evaluate_matching_predictions, format_score_table, read_jsonl, write_jsonl


RELATION = "personHasCityOfDeath"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--glob", action="append", default=[])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def key(row: dict) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def death_index(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {
        key(row): row
        for row in rows
        if row.get("Relation") == RELATION and "SubjectEntity" in row and "ObjectEntities" in row
    }


def relation_f1(pred_rows: list[dict], gold_rows: list[dict]) -> float:
    return evaluate_matching_predictions(pred_rows, gold_rows)[RELATION]["macro-f1"]


def score_on_keys(candidate: dict[tuple[str, str], dict], gold_by_key: dict[tuple[str, str], dict], keys: list[tuple[str, str]]) -> float:
    return relation_f1([candidate[k] for k in keys], [gold_by_key[k] for k in keys])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_rows = read_jsonl(args.baseline)
    gold_rows = [row for row in read_jsonl(args.gold) if row["Relation"] == RELATION]
    gold_by_key = {key(row): row for row in gold_rows}
    death_keys = [key(row) for row in gold_rows]
    baseline_death = death_index(baseline_rows)

    paths = {args.baseline}
    for pattern in args.glob:
        paths.update(Path().glob(pattern))

    candidates: dict[str, dict[tuple[str, str], dict]] = {}
    skipped = []
    for path in sorted(paths):
        if path.suffix != ".jsonl" or not path.exists():
            continue
        try:
            rows = read_jsonl(path)
        except Exception as exc:  # noqa: BLE001
            skipped.append({"path": str(path), "reason": repr(exc)})
            continue
        idx = death_index(rows)
        if not all(k in idx for k in death_keys):
            skipped.append({"path": str(path), "reason": f"death rows {len(idx)}; not full coverage"})
            continue
        label = str(path)
        candidates[label] = {k: idx[k] for k in death_keys}

    if not candidates:
        raise SystemExit("No full-coverage death-city candidates found.")

    full_scores = []
    for label, idx in candidates.items():
        full_scores.append(
            {
                "label": label,
                "death_f1": score_on_keys(idx, gold_by_key, death_keys),
                "avg_preds": sum(len(idx[k]["ObjectEntities"]) for k in death_keys) / len(death_keys),
                "empty": sum(1 for k in death_keys if not idx[k]["ObjectEntities"]),
            }
        )
    full_scores.sort(key=lambda row: row["death_f1"], reverse=True)

    fold_choices = []
    crossfit_death_rows = []
    for fold in range(args.folds):
        train_keys = [k for k in death_keys if stable_fold(gold_by_key[k], args.folds) != fold]
        heldout_keys = [k for k in death_keys if stable_fold(gold_by_key[k], args.folds) == fold]
        ranked = []
        for label, idx in candidates.items():
            ranked.append((score_on_keys(idx, gold_by_key, train_keys), label))
        ranked.sort(reverse=True)
        chosen_score, chosen_label = ranked[0]
        fold_choices.append(
            {
                "fold": fold,
                "chosen": chosen_label,
                "train_death_f1": chosen_score,
                "heldout_death_f1": score_on_keys(candidates[chosen_label], gold_by_key, heldout_keys),
                "heldout_rows": len(heldout_keys),
            }
        )
        crossfit_death_rows.extend(candidates[chosen_label][k] for k in heldout_keys)

    crossfit_death_rows.sort(key=lambda row: death_keys.index(key(row)))
    crossfit_death_f1 = relation_f1(crossfit_death_rows, gold_rows)

    oracle_death_rows = []
    oracle_row_choices = []
    for k in death_keys:
        row_scores = []
        for label, idx in candidates.items():
            row_f1 = relation_f1([idx[k]], [gold_by_key[k]])
            row_scores.append((row_f1, label))
        row_scores.sort(reverse=True)
        best_f1, best_label = row_scores[0]
        oracle_death_rows.append(candidates[best_label][k])
        oracle_row_choices.append({"subject": k[0], "chosen": best_label, "row_f1": best_f1})
    oracle_death_f1 = relation_f1(oracle_death_rows, gold_rows)

    crossfit_by_key = {key(row): row for row in crossfit_death_rows}
    oracle_by_key = {key(row): row for row in oracle_death_rows}
    crossfit_full = [crossfit_by_key[key(row)] if row["Relation"] == RELATION else row for row in baseline_rows]
    oracle_full = [oracle_by_key[key(row)] if row["Relation"] == RELATION else row for row in baseline_rows]

    crossfit_path = args.output_dir / "deathcity_crossfit_candidate_selection.jsonl"
    oracle_path = args.output_dir / "deathcity_row_oracle_non_candidate.jsonl"
    write_jsonl(crossfit_path, crossfit_full)
    write_jsonl(oracle_path, oracle_full)
    crossfit_summary = evaluate_matching_predictions(crossfit_full, read_jsonl(args.gold))
    oracle_summary = evaluate_matching_predictions(oracle_full, read_jsonl(args.gold))
    crossfit_path.with_suffix(".summary.json").write_text(json.dumps(crossfit_summary, indent=2, ensure_ascii=False) + "\n")
    oracle_path.with_suffix(".summary.json").write_text(json.dumps(oracle_summary, indent=2, ensure_ascii=False) + "\n")

    report = {
        "baseline": str(args.baseline),
        "candidate_count": len(candidates),
        "skipped": skipped,
        "full_scores_top30": full_scores[:30],
        "fold_choices": fold_choices,
        "crossfit_death_f1": crossfit_death_f1,
        "oracle_death_f1": oracle_death_f1,
        "crossfit_path": str(crossfit_path),
        "crossfit_sha256": hashlib.sha256(crossfit_path.read_bytes()).hexdigest(),
        "oracle_path": str(oracle_path),
        "oracle_sha256": hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
        "oracle_row_choices": oracle_row_choices,
        "crossfit_summary": crossfit_summary,
        "oracle_summary": oracle_summary,
    }
    (args.output_dir / "deathcity_crossfit_candidate_selection_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    print("Top full candidates:")
    for row in full_scores[:15]:
        print(f"{row['death_f1']:.10f} avg={row['avg_preds']:.2f} empty={row['empty']:3d} {row['label']}")
    print("Fold choices:")
    for row in fold_choices:
        print(
            f"fold={row['fold']} train={row['train_death_f1']:.10f} "
            f"heldout={row['heldout_death_f1']:.10f} {row['chosen']}"
        )
    print("Cross-fit full summary:")
    print(format_score_table(crossfit_summary))
    print("Oracle full summary, non-candidate:")
    print(format_score_table(oracle_summary))
    print(f"Wrote {crossfit_path} sha={report['crossfit_sha256']}")
    print(f"Wrote {oracle_path} sha={report['oracle_sha256']}")


if __name__ == "__main__":
    main()
