#!/usr/bin/env python3
"""Diagnose train-vocabulary pruning for city-of-death predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    read_jsonl,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260625_latest_area_scale_variant_sweep"
    / "area_scale_0p1_min1_max100_append_cap3.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_deathcity_train_vocab_prune"
POLICIES = ["drop_nontrain", "drop_train", "empty_if_nontrain", "empty_if_train"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def train_death_vocab(train_rows: list[dict[str, Any]]) -> set[str]:
    return {
        normalize_string(obj)
        for row in train_rows
        if row.get("Relation") == "personHasCityOfDeath"
        for obj in canonical_objects(row)
        if normalize_string(obj)
    }


def apply_policy(
    rows: list[dict[str, Any]],
    vocab: set[str],
    policy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = deepcopy(rows)
    changes = []
    for row in out:
        if row.get("Relation") != "personHasCityOfDeath":
            continue
        old = canonical_objects(row)
        if policy == "drop_nontrain":
            new = [obj for obj in old if normalize_string(obj) in vocab]
        elif policy == "drop_train":
            new = [obj for obj in old if normalize_string(obj) not in vocab]
        elif policy == "empty_if_nontrain":
            new = [] if any(normalize_string(obj) not in vocab for obj in old) else old
        elif policy == "empty_if_train":
            new = [] if any(normalize_string(obj) in vocab for obj in old) else old
        else:
            raise ValueError(f"Unknown policy: {policy}")
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "policy": policy,
                    "old": "|".join(old),
                    "new": "|".join(new),
                    "old_in_train_vocab": "|".join(
                        str(normalize_string(obj) in vocab).lower() for obj in old
                    ),
                }
            )
    return out, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    rows = read_jsonl(args.baseline)
    gold = read_jsonl(args.gold)
    train_rows = read_jsonl(args.train)
    vocab = train_death_vocab(train_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_summary = evaluate_predictions(rows, gold)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "gold": str(args.gold),
        "train": str(args.train),
        "train_death_vocab_size": len(vocab),
        "baseline_macro_f1": baseline_summary["*** All Relations ***"]["macro-f1"],
        "baseline_death_f1": baseline_summary["personHasCityOfDeath"]["macro-f1"],
        "baseline_death_p": baseline_summary["personHasCityOfDeath"]["macro-p"],
        "baseline_death_r": baseline_summary["personHasCityOfDeath"]["macro-r"],
        "runs": [],
    }

    vocab_path = args.output_dir / "train_death_city_vocab.txt"
    vocab_path.write_text("\n".join(sorted(vocab)) + "\n")
    report["train_death_vocab"] = str(vocab_path)
    report["train_death_vocab_sha256"] = sha256(vocab_path)

    for policy in POLICIES:
        candidate, changes = apply_policy(rows, vocab, policy)
        output = args.output_dir / f"{policy}.jsonl"
        write_jsonl(output, candidate)
        summary = evaluate_predictions(candidate, gold)
        summary_path = output.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        changes_path = output.with_suffix(".changes.tsv")
        write_tsv(changes_path, changes, ["SubjectEntity", "policy", "old", "new", "old_in_train_vocab"])
        report["runs"].append(
            {
                "policy": policy,
                "output": str(output),
                "summary": str(summary_path),
                "changes": str(changes_path),
                "changed_rows": len(changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "death_f1": summary["personHasCityOfDeath"]["macro-f1"],
                "death_p": summary["personHasCityOfDeath"]["macro-p"],
                "death_r": summary["personHasCityOfDeath"]["macro-r"],
                "sha256": sha256(output),
            }
        )

    report["runs"].sort(key=lambda row: (row["macro_f1"], row["death_f1"]), reverse=True)
    report_path = args.output_dir / "deathcity_train_vocab_prune_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "top": report["runs"]}, indent=2, ensure_ascii=False))
    print(f"Report SHA-256: {sha256(report_path)}")


if __name__ == "__main__":
    main()
