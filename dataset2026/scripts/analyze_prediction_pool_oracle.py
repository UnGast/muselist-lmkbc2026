#!/usr/bin/env python3
"""Measure train-only complementarity across an archived prediction pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import RELATION_TYPE, evaluate_per_sr_pair
from lmkbc_utils import read_jsonl


Key = tuple[str, str]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keyed(rows: list[dict[str, Any]]) -> dict[Key, dict[str, Any]]:
    return {(row["SubjectEntity"], row["Relation"]): row for row in rows}


def row_f1(prediction: dict[str, Any], gold: dict[str, Any]) -> float:
    return evaluate_per_sr_pair([prediction], [gold], RELATION_TYPE)[0]["f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--search-root", type=Path, required=True)
    parser.add_argument("--include", action="append", required=True)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--min-sources", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    include = [re.compile(pattern, re.IGNORECASE) for pattern in args.include]
    exclude = [re.compile(pattern, re.IGNORECASE) for pattern in args.exclude]
    paths = []
    for path in sorted(args.search_root.rglob("predictions.jsonl")):
        relative = str(path.relative_to(args.search_root))
        if any(pattern.search(relative) for pattern in include) and not any(
            pattern.search(relative) for pattern in exclude
        ):
            paths.append(path)

    gold_rows = read_jsonl(args.gold)
    gold_by_key = keyed(gold_rows)
    sources: list[dict[str, Any]] = []
    predictions_by_key: dict[Key, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for path in paths:
        rows = read_jsonl(path)
        matching = []
        for key, row in keyed(rows).items():
            if key in gold_by_key:
                predictions_by_key[key].append((str(path), row))
                matching.append(key)
        sources.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "rows": len(rows),
                "matching_gold_keys": len(matching),
            }
        )

    eligible = {
        key: candidates
        for key, candidates in predictions_by_key.items()
        if len(candidates) >= args.min_sources
    }
    by_relation: dict[str, list[Key]] = defaultdict(list)
    for key in eligible:
        by_relation[key[1]].append(key)

    relation_reports = {}
    for relation, keys in sorted(by_relation.items()):
        source_scores: dict[str, list[float]] = defaultdict(list)
        oracle_scores = []
        oracle_source_counts: dict[str, int] = defaultdict(int)
        for key in keys:
            scored = []
            for source, prediction in eligible[key]:
                score = row_f1(prediction, gold_by_key[key])
                source_scores[source].append(score)
                scored.append((score, source))
            best_score, best_source = max(scored, key=lambda item: (item[0], item[1]))
            oracle_scores.append(best_score)
            oracle_source_counts[best_source] += 1

        ranked_sources = sorted(
            (
                {
                    "path": source,
                    "covered_keys": len(scores),
                    "macro_f1_on_covered_keys": sum(scores) / len(scores),
                }
                for source, scores in source_scores.items()
            ),
            key=lambda row: (-row["macro_f1_on_covered_keys"], -row["covered_keys"], row["path"]),
        )
        relation_reports[relation] = {
            "eligible_keys": len(keys),
            "row_oracle_macro_f1": sum(oracle_scores) / len(oracle_scores),
            "best_sources": ranked_sources[:10],
            "oracle_source_counts": dict(sorted(oracle_source_counts.items())),
        }

    report = {
        "purpose": "Diagnostic train-only row oracle; not a selectable policy or candidate.",
        "gold": str(args.gold),
        "gold_sha256": sha256(args.gold),
        "search_root": str(args.search_root),
        "include_patterns": args.include,
        "exclude_patterns": args.exclude,
        "min_sources": args.min_sources,
        "source_count": len(sources),
        "sources": sources,
        "relations": relation_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
