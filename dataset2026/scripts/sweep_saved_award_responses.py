#!/usr/bin/env python3
"""Sweep saved award response files with a cached award scorer.

The official evaluator is correct but slow for thousands of award variants
because each call re-normalizes the large award alias sets. This script caches
the validation award aliases and uses the same matching logic for the 10 award
rows, then verifies the best merged artifact once with the official evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from lmkbc_utils import (  # noqa: E402
    aggregate_samples,
    dedupe_preserve_order,
    evaluate_matching_predictions,
    normalize_string,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def max_string_tp(preds: list[str], alias_sets: list[set[str]]) -> tuple[int, int, int]:
    unique_preds = list({normalize_string(p) for p in preds if isinstance(p, str)})
    adj = [{j for j, aliases in enumerate(alias_sets) if pred in aliases} for pred in unique_preds]
    match_gold_to_pred: dict[int, int] = {}

    def try_augment(pred_idx: int, visited: set[int]) -> bool:
        for gold_idx in adj[pred_idx]:
            if gold_idx in visited:
                continue
            visited.add(gold_idx)
            if gold_idx not in match_gold_to_pred or try_augment(match_gold_to_pred[gold_idx], visited):
                match_gold_to_pred[gold_idx] = pred_idx
                return True
        return False

    for pred_idx in range(len(unique_preds)):
        try_augment(pred_idx, set())

    return len(match_gold_to_pred), len(unique_preds), len(alias_sets)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    current = read_jsonl(args.current)
    gold = read_jsonl(args.gold)
    current_summary = evaluate_matching_predictions(current, gold)
    current_macro = current_summary["*** All Relations ***"]["macro-f1"]
    current_award = current_summary["awardWonBy"]["macro-f1"]
    total_rows = len(gold)

    current_award_rows = [row for row in current if row["Relation"] == "awardWonBy"]
    gold_award_rows = [row for row in gold if row["Relation"] == "awardWonBy"]
    award_row_count = len(gold_award_rows)

    alias_sets_by_subject: dict[str, list[set[str]]] = {}
    for row in gold_award_rows:
        alias_sets = []
        for aliases in row["ObjectEntities"]:
            if isinstance(aliases, str):
                aliases = [aliases]
            alias_sets.append({normalize_string(alias) for alias in aliases})
        alias_sets_by_subject[row["SubjectEntity"]] = alias_sets

    def award_score(rows: list[dict]) -> tuple[float, float, float]:
        f1s = []
        precisions = []
        recalls = []
        for row in rows:
            tp, pred_count, gold_count = max_string_tp(row["ObjectEntities"], alias_sets_by_subject[row["SubjectEntity"]])
            precision = tp / pred_count if pred_count else 1.0
            recall = tp / gold_count if gold_count else 1.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            f1s.append(f1)
            precisions.append(precision)
            recalls.append(recall)
        return sum(f1s) / len(f1s), sum(precisions) / len(precisions), sum(recalls) / len(recalls)

    def full_macro_from_award(award_f1: float) -> float:
        return current_macro + (award_f1 - current_award) * award_row_count / total_rows

    def parsed_samples(path: Path) -> dict[tuple[str, str], list[list[str]]]:
        grouped: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
        for row in read_jsonl(path):
            if row.get("Relation") != "awardWonBy":
                continue
            raw = row.get("parsed")
            if raw is None:
                raw = row.get("raw")
            grouped[(row["SubjectEntity"], row["Relation"])].append(parse_object_list(raw))
        return grouped

    def pred_rows(grouped: dict[tuple[str, str], list[list[str]]], threshold: float, min_count: int) -> list[dict]:
        return [
            {
                "SubjectEntity": key[0],
                "Relation": key[1],
                "ObjectEntities": aggregate_samples("awardWonBy", grouped[key], threshold, min_count),
            }
            for key in sorted(grouped)
        ]

    def merge_award_rows(candidate_index: dict[tuple[str, str], dict], mode: str, cap: int | None = None) -> list[dict]:
        merged = []
        for row in current_award_rows:
            key = (row["SubjectEntity"], row["Relation"])
            candidate_objects = candidate_index.get(key, {"ObjectEntities": []})["ObjectEntities"]
            if mode == "replace":
                objects = list(candidate_objects)
            elif mode == "candidate_primary_fallback":
                objects = list(candidate_objects) if candidate_objects else list(row["ObjectEntities"])
            elif mode == "union":
                objects = dedupe_preserve_order(list(row["ObjectEntities"]) + list(candidate_objects))
            else:
                raise ValueError(mode)
            if cap:
                objects = objects[:cap]
            merged.append({"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"], "ObjectEntities": objects})
        return merged

    rows = []
    source_pred_cache = []
    award_files = sorted(args.runs.glob("**/*award*responses.jsonl"))
    for path in award_files:
        grouped = parsed_samples(path)
        if not grouped:
            continue
        for threshold in [0.15, 0.25, 0.34, 0.5, 0.67, 1.0]:
            for min_count in [1, 2, 3, 4, 5]:
                preds = pred_rows(grouped, threshold, min_count)
                candidate_index = {(row["SubjectEntity"], row["Relation"]): row for row in preds}
                for mode in ["replace", "candidate_primary_fallback", "union"]:
                    for cap in [None, 60, 120]:
                        award_rows = merge_award_rows(candidate_index, mode, cap)
                        award_f1, precision, recall = award_score(award_rows)
                        rows.append(
                            {
                                "kind": "source",
                                "source": str(path),
                                "threshold": threshold,
                                "min_count": min_count,
                                "mode": mode,
                                "cap": cap,
                                "macro": full_macro_from_award(award_f1),
                                "award": award_f1,
                                "p": precision,
                                "r": recall,
                                "pred_objs": sum(len(row["ObjectEntities"]) for row in award_rows),
                            }
                        )
        source_pred_cache.append((str(path), pred_rows(grouped, 0.15, 1)))

    for min_sources in [1, 2, 3, 4, 5, 6, 7, 8]:
        counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        display: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
        for _, preds in source_pred_cache:
            for row in preds:
                key = (row["SubjectEntity"], row["Relation"])
                seen = set()
                for obj in row["ObjectEntities"]:
                    norm = normalize_string(obj)
                    if not norm or norm in seen:
                        continue
                    seen.add(norm)
                    counts[key][norm] += 1
                    display[key].setdefault(norm, obj)
        preds = []
        for key, counter in counts.items():
            objects = sorted([display[key][norm] for norm, vote_count in counter.items() if vote_count >= min_sources], key=normalize_string)
            preds.append({"SubjectEntity": key[0], "Relation": key[1], "ObjectEntities": objects})
        candidate_index = {(row["SubjectEntity"], row["Relation"]): row for row in preds}
        for mode in ["replace", "candidate_primary_fallback", "union"]:
            for cap in [None, 60, 120, 200]:
                award_rows = merge_award_rows(candidate_index, mode, cap)
                award_f1, precision, recall = award_score(award_rows)
                rows.append(
                    {
                        "kind": "multi_source",
                        "source": "all_award_response_files_t015_min1",
                        "threshold": None,
                        "min_count": min_sources,
                        "mode": mode,
                        "cap": cap,
                        "macro": full_macro_from_award(award_f1),
                        "award": award_f1,
                        "p": precision,
                        "r": recall,
                        "pred_objs": sum(len(row["ObjectEntities"]) for row in award_rows),
                    }
                )

    rows.sort(key=lambda row: row["macro"], reverse=True)
    (args.output_dir / "sweep_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")

    best = rows[0]
    if best["kind"] == "source":
        grouped = parsed_samples(Path(best["source"]))
        preds = pred_rows(grouped, best["threshold"], best["min_count"])
    else:
        counts = defaultdict(Counter)
        display = defaultdict(dict)
        for _, preds0 in source_pred_cache:
            for row in preds0:
                key = (row["SubjectEntity"], row["Relation"])
                seen = set()
                for obj in row["ObjectEntities"]:
                    norm = normalize_string(obj)
                    if not norm or norm in seen:
                        continue
                    seen.add(norm)
                    counts[key][norm] += 1
                    display[key].setdefault(norm, obj)
        preds = []
        for key, counter in counts.items():
            objects = sorted([display[key][norm] for norm, vote_count in counter.items() if vote_count >= best["min_count"]], key=normalize_string)
            preds.append({"SubjectEntity": key[0], "Relation": key[1], "ObjectEntities": objects})

    candidate_index = {(row["SubjectEntity"], row["Relation"]): row for row in preds}
    award_by_key = {
        (row["SubjectEntity"], row["Relation"]): row
        for row in merge_award_rows(candidate_index, best["mode"], best["cap"])
    }
    merged = [award_by_key[(row["SubjectEntity"], row["Relation"])] if row["Relation"] == "awardWonBy" else row for row in current]
    best_path = args.output_dir / "best_saved_award_resweep_probe.jsonl"
    write_jsonl(best_path, merged)
    summary = evaluate_matching_predictions(merged, gold)
    best_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(f"current_macro {current_macro:.10f} current_award {current_award:.10f}")
    print(f"files {len(source_pred_cache)} variants {len(rows)}")
    for row in rows[:40]:
        print(
            f"macro={row['macro']:.10f} award={row['award']:.10f} p={row['p']:.10f} r={row['r']:.10f} "
            f"objs={row['pred_objs']:4d} {row['kind']} {row['mode']} cap={row['cap']} "
            f"min={row['min_count']} th={row['threshold']} {row['source']}"
        )
    print(
        "best_path",
        best_path,
        "macro_check",
        f"{summary['*** All Relations ***']['macro-f1']:.10f}",
        "award_check",
        f"{summary['awardWonBy']['macro-f1']:.10f}",
        "sha",
        hashlib.sha256(best_path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
