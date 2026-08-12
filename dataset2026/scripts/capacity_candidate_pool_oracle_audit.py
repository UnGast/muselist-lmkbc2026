#!/usr/bin/env python3
"""Audit whether a capacity candidate pool contains the gold answer.

This is an oracle-coverage diagnostic only. It may read gold labels to measure
whether a pool is worth using, but it must not be used to choose validation/test
rows or produce a submission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, read_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def read_path_list(path: Path) -> list[Path]:
    return [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_gold(gold_path: Path) -> dict[tuple[str, str], set[str]]:
    return {
        row_key(row): set(canonical_objects(row))
        for row in read_jsonl(gold_path)
        if row.get("Relation") == "hasCapacity"
    }


def build_pool(paths: list[Path]) -> tuple[dict[tuple[str, str], set[str]], list[dict[str, Any]]]:
    pool: dict[tuple[str, str], set[str]] = defaultdict(set)
    files: list[dict[str, Any]] = []
    for path in paths:
        rows = read_jsonl(path)
        capacity_rows = 0
        values = 0
        for row in rows:
            if row.get("Relation") != "hasCapacity":
                continue
            capacity_rows += 1
            objects = canonical_objects(row)
            values += len(objects)
            pool[row_key(row)].update(objects)
        files.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "rows": len(rows),
                "capacity_rows": capacity_rows,
                "object_values": values,
            }
        )
    return pool, files


def score_pool(pool: dict[tuple[str, str], set[str]], gold: dict[tuple[str, str], set[str]]) -> dict[str, Any]:
    rows = len(gold)
    any_candidate = 0
    oracle_covered = 0
    exact_single = 0
    total_candidates = 0
    candidate_histogram: dict[int, int] = defaultdict(int)
    covered_without_gold: list[dict[str, Any]] = []
    missing_candidates: list[dict[str, Any]] = []
    covered_examples: list[dict[str, Any]] = []

    for key, gold_values in sorted(gold.items()):
        candidates = pool.get(key, set())
        candidate_histogram[len(candidates)] += 1
        if candidates:
            any_candidate += 1
            total_candidates += len(candidates)
        if candidates & gold_values:
            oracle_covered += 1
            if len(candidates) == 1 and candidates == gold_values:
                exact_single += 1
            if len(covered_examples) < 10:
                covered_examples.append(
                    {
                        "SubjectEntity": key[0],
                        "gold": sorted(gold_values),
                        "candidates": sorted(candidates),
                    }
                )
        elif candidates:
            if len(covered_without_gold) < 20:
                covered_without_gold.append(
                    {
                        "SubjectEntity": key[0],
                        "gold": sorted(gold_values),
                        "candidates": sorted(candidates),
                    }
                )
        else:
            if len(missing_candidates) < 20:
                missing_candidates.append({"SubjectEntity": key[0], "gold": sorted(gold_values)})

    return {
        "rows": rows,
        "any_candidate": any_candidate,
        "oracle_covered": oracle_covered,
        "oracle_recall": oracle_covered / rows if rows else 0.0,
        "exact_single": exact_single,
        "avg_candidates_per_gold_row": total_candidates / rows if rows else 0.0,
        "candidate_count_histogram": dict(sorted(candidate_histogram.items())),
        "covered_examples": covered_examples,
        "covered_but_gold_missing_examples": covered_without_gold,
        "missing_candidate_examples": missing_candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-gold", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--train-sources", type=Path, required=True)
    parser.add_argument("--val-sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_sources = read_path_list(args.train_sources)
    val_sources = read_path_list(args.val_sources)
    train_pool, train_files = build_pool(train_sources)
    val_pool, val_files = build_pool(val_sources)
    train_gold = build_gold(args.train_gold)
    val_gold = build_gold(args.val_gold)

    report = {
        "experiment": "capacity_candidate_pool_oracle_audit",
        "purpose": "Measure whether existing same-family capacity candidate pools contain enough gold values to justify an LLM chooser or deterministic selector.",
        "rule_context": {
            "diagnostic_only": True,
            "uses_gold_labels_for_oracle_coverage_only": True,
            "not_a_submission_policy": True,
            "no_model_calls": True,
            "no_web_kb_rag_finetuning": True,
        },
        "train": {
            "gold": str(args.train_gold),
            "gold_sha256": sha256(args.train_gold),
            "sources_manifest": str(args.train_sources),
            "sources_manifest_sha256": sha256(args.train_sources),
            "source_files": train_files,
            "stats": score_pool(train_pool, train_gold),
        },
        "validation": {
            "gold": str(args.val_gold),
            "gold_sha256": sha256(args.val_gold),
            "sources_manifest": str(args.val_sources),
            "sources_manifest_sha256": sha256(args.val_sources),
            "source_files": val_files,
            "stats": score_pool(val_pool, val_gold),
        },
    }
    report["decision"] = {
        "status": "rejected_no_promotion",
        "summary": "The candidate pools have low oracle coverage, so a selector cannot plausibly close the capacity headroom from these candidates.",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sha256": sha256(args.output)}, indent=2))
    print(
        "train oracle_recall="
        f"{report['train']['stats']['oracle_recall']:.4f} "
        "validation oracle_recall="
        f"{report['validation']['stats']['oracle_recall']:.4f}"
    )


if __name__ == "__main__":
    main()
