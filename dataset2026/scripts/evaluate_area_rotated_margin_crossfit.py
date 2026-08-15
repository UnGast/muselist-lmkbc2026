#!/usr/bin/env python3
"""Cross-fit confidence and support for rotated hasArea candidate choices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from crossfit_logprob_abstention import answer_token_features
from evaluate_capacity_choice_logprob_gate import key, strict_choice
from lmkbc_utils import canonical_objects, evaluate_predictions, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply(rows, evidence, threshold, support):
    out = deepcopy(rows)
    changed = 0
    for row in out:
        votes = Counter()
        for choice, margin in evidence.get(key(row), []):
            if choice and math.isfinite(margin) and margin >= threshold:
                votes[choice[0]] += 1
        ranked = votes.most_common()
        if not ranked or ranked[0][1] < support or (len(ranked) > 1 and ranked[1][1] == ranked[0][1]):
            continue
        value = [ranked[0][0]]
        if canonical_objects(row) != value:
            row["ObjectEntities"] = value
            changed += 1
    return out, changed


def score(rows, gold, relation):
    return evaluate_predictions(rows, gold)[relation]["macro-f1"]


def select(rows, gold, evidence, thresholds, relation):
    choices = []
    for support in (1, 2, 3):
        for threshold in thresholds:
            output, changed = apply(rows, evidence, threshold, support)
            choices.append((score(output, gold, relation), -changed, support, threshold, output, changed))
    return max(choices, key=lambda item: item[:4])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, nargs="+", required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--relation", default="hasArea")
    parser.add_argument("--feature", default="answer_mean_margin")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    gold_all = read_jsonl(args.gold)
    gold_by_key = {key(row): row for row in gold_all}
    rows = [row for row in read_jsonl(args.baseline) if row.get("Relation") == args.relation and key(row) in gold_by_key]
    gold = [gold_by_key[key(row)] for row in rows]
    evidence = defaultdict(list)
    margins = set()
    for path in args.responses:
        for row in read_jsonl(path):
            choice = strict_choice(row)
            features = answer_token_features(row, choice) or {}
            margin = float(features.get(args.feature, math.nan))
            evidence[key(row)].append((choice, margin))
            if choice and math.isfinite(margin):
                margins.add(margin)
    values = sorted(margins)
    thresholds = [math.inf, *reversed([(a + b) / 2 for a, b in zip(values, values[1:])]), -math.inf]
    full_score, _, full_support, full_threshold, full_output, full_changes = select(rows, gold, evidence, thresholds, args.relation)
    oof = deepcopy(rows)
    selected = Counter()
    for held in range(len(rows)):
        train_rows = [row for i, row in enumerate(rows) if i != held]
        train_gold = [row for i, row in enumerate(gold) if i != held]
        _, _, support, threshold, _, _ = select(train_rows, train_gold, evidence, thresholds, args.relation)
        selected[f"support={support};threshold={threshold}"] += 1
        oof[held] = apply([rows[held]], evidence, threshold, support)[0][0]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    full_path = args.output_dir / "full.predictions.jsonl"
    oof_path = args.output_dir / "oof.predictions.jsonl"
    write_jsonl(full_path, full_output)
    write_jsonl(oof_path, oof)
    report = {
        "rows": len(rows),
        "relation": args.relation,
        "feature": args.feature,
        "baseline_relation_f1": score(rows, gold, args.relation),
        "full_relation_f1": full_score,
        "full_support": full_support,
        "full_threshold": full_threshold,
        "full_changed_rows": full_changes,
        "oof_relation_f1": score(oof, gold, args.relation),
        "oof_changed_rows": sum(canonical_objects(a) != canonical_objects(b) for a, b in zip(rows, oof)),
        "selected_policy_counts": dict(selected),
        "responses": [{"path": str(path), "sha256": sha256(path)} for path in args.responses],
        "full_predictions_sha256": sha256(full_path),
        "oof_predictions_sha256": sha256(oof_path),
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    print(f"report_sha256={sha256(report_path)}")


if __name__ == "__main__":
    main()
