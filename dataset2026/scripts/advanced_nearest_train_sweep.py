#!/usr/bin/env python3
"""Sweep simple released-train nearest-neighbor fallbacks.

This is a diagnostic for legal train-only propagation. It should not be treated
as hidden-test-safe without robustness and churn review.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, read_jsonl, write_jsonl


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", normalize_string(text))


def token_jaccard(left: str, right: str) -> float:
    left_tokens = set(tokens(left))
    right_tokens = set(tokens(right))
    if not left_tokens and not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def containment(left: str, right: str) -> float:
    left_norm = normalize_string(left)
    right_norm = normalize_string(right)
    if not left_norm or not right_norm:
        return 0.0
    shorter, longer = (left_norm, right_norm) if len(left_norm) < len(right_norm) else (right_norm, left_norm)
    return len(shorter) / len(longer) if shorter in longer else 0.0


def similarity(left: str, right: str, metric: str) -> float:
    if metric == "seq":
        return difflib.SequenceMatcher(None, normalize_string(left), normalize_string(right)).ratio()
    if metric == "jacc":
        return token_jaccard(left, right)
    if metric == "blend":
        return max(
            difflib.SequenceMatcher(None, normalize_string(left), normalize_string(right)).ratio(),
            token_jaccard(left, right),
            containment(left, right),
        )
    raise ValueError(f"unknown metric: {metric}")


def combine(old: list[str], new: list[str], mode: str) -> list[str]:
    if mode == "replace":
        return new
    if mode == "fallback":
        return old if old else new
    if mode == "union":
        seen: set[str] = set()
        output: list[str] = []
        for value in old + new:
            key = normalize_string(str(value))
            if key and key not in seen:
                seen.add(key)
                output.append(str(value))
        return output
    if mode == "intersect":
        new_keys = {normalize_string(str(value)) for value in new}
        return [value for value in old if normalize_string(str(value)) in new_keys]
    raise ValueError(f"unknown mode: {mode}")


def best_train_match(row: dict[str, Any], train_rows: list[dict[str, Any]], metric: str) -> tuple[float, dict[str, Any] | None]:
    best_score = -1.0
    best_row = None
    for train_row in train_rows:
        score = similarity(row["SubjectEntity"], train_row["SubjectEntity"], metric)
        if score > best_score:
            best_score = score
            best_row = train_row
    return best_score, best_row


def parse_thresholds(raw: str) -> list[float]:
    return [float(item) for item in raw.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--relations", default="awardWonBy,hasArea,hasCapacity,personHasCityOfDeath")
    parser.add_argument("--metrics", default="seq,jacc,blend")
    parser.add_argument("--modes", default="replace,fallback,union,intersect")
    parser.add_argument("--thresholds", default=",".join(f"{value / 100:.2f}" for value in range(20, 96, 5)))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--write-top", type=int, default=5)
    args = parser.parse_args()

    base_rows = read_jsonl(args.base)
    train_rows = read_jsonl(args.train)
    gold_rows = read_jsonl(args.gold)
    relations = [item.strip() for item in args.relations.split(",") if item.strip()]
    metrics = [item.strip() for item in args.metrics.split(",") if item.strip()]
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    thresholds = parse_thresholds(args.thresholds)

    train_by_relation: dict[str, list[dict[str, Any]]] = {}
    for row in train_rows:
        if row["Relation"] in relations and canonical_objects(row):
            train_by_relation.setdefault(row["Relation"], []).append(row)

    base_score = evaluate_predictions(base_rows, gold_rows)["*** All Relations ***"]["macro-f1"]
    results = []
    for relation in relations:
        relation_rows = [row for row in base_rows if row["Relation"] == relation]
        for metric in metrics:
            nearest = {
                row["SubjectEntity"]: best_train_match(row, train_by_relation.get(relation, []), metric)
                for row in relation_rows
            }
            for mode in modes:
                for threshold in thresholds:
                    candidate = []
                    changes = []
                    for row in base_rows:
                        new_row = dict(row)
                        if row["Relation"] == relation:
                            score, train_match = nearest[row["SubjectEntity"]]
                            train_objects = canonical_objects(train_match) if train_match is not None and score >= threshold else []
                            old_objects = list(row.get("ObjectEntities", []))
                            objects = combine(old_objects, train_objects, mode)
                            if objects != old_objects:
                                changes.append(
                                    {
                                        "SubjectEntity": row["SubjectEntity"],
                                        "Relation": relation,
                                        "score": score,
                                        "match": train_match["SubjectEntity"] if train_match else None,
                                        "old": old_objects,
                                        "new": objects,
                                    }
                                )
                            new_row["ObjectEntities"] = objects
                        candidate.append(new_row)
                    summary = evaluate_predictions(candidate, gold_rows)
                    results.append(
                        {
                            "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                            "relation_f1": summary[relation]["macro-f1"],
                            "changed_rows": len(changes),
                            "relation": relation,
                            "metric": metric,
                            "mode": mode,
                            "threshold": threshold,
                            "candidate": candidate,
                            "changes": changes,
                        }
                    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(results, key=lambda item: item["macro_f1"], reverse=True)
    report = []
    for index, item in enumerate(ranked, start=1):
        item_report = {key: item[key] for key in ("macro_f1", "relation_f1", "changed_rows", "relation", "metric", "mode", "threshold")}
        report.append(item_report)
        if index <= args.write_top and item["changed_rows"] and item["macro_f1"] >= base_score:
            stem = f"advanced_nearest_{index}_{item['relation']}_{item['metric']}_{item['mode']}_{int(item['threshold'] * 100):02d}"
            output = args.output_dir / f"{stem}.jsonl"
            changes = args.output_dir / f"{stem}.changes.json"
            write_jsonl(output, item["candidate"])
            changes.write_text(json.dumps(item["changes"], indent=2, ensure_ascii=False) + "\n")
            item_report["output"] = str(output)
            item_report["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
            item_report["changes"] = str(changes)
            item_report["changes_sha256"] = hashlib.sha256(changes.read_bytes()).hexdigest()

    report_path = args.output_dir / "advanced_nearest_sweep_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Base macro-F1: {base_score:.10f}")
    print("macro_f1 relation_f1 changed relation metric mode threshold")
    for item in report[:20]:
        print(
            f"{item['macro_f1']:.10f} {item['relation_f1']:.10f} {item['changed_rows']} "
            f"{item['relation']} {item['metric']} {item['mode']} {item['threshold']:.2f}"
        )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
