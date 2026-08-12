#!/usr/bin/env python3
"""Diagnose award pruning by cross-award frequency and released-train vocabulary."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, read_jsonl, write_jsonl


def train_award_vocab(train_rows: list[dict]) -> set[str]:
    vocab = set()
    for row in train_rows:
        if row["Relation"] != "awardWonBy":
            continue
        for item in row.get("ObjectEntities", []):
            values = item if isinstance(item, list) else [item]
            for value in values:
                vocab.add(normalize_string(str(value)))
    return vocab


def value_subject_counts(rows: list[dict]) -> Counter[str]:
    subjects_by_value: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["Relation"] != "awardWonBy":
            continue
        for value in canonical_objects(row):
            subjects_by_value[normalize_string(value)].add(row["SubjectEntity"])
    return Counter({value: len(subjects) for value, subjects in subjects_by_value.items()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--write-best", action="store_true")
    args = parser.parse_args()

    rows0 = read_jsonl(args.input)
    gold = read_jsonl(args.gold)
    train_vocab = train_award_vocab(read_jsonl(args.train))
    counts = value_subject_counts(rows0)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    settings = []
    for threshold in [2, 3, 4, 5, 6]:
        for train_policy in ["unseen_only", "seen_only", "all"]:
            for keep_if_sole in [False, True]:
                settings.append((threshold, train_policy, keep_if_sole))

    results = []
    best = None
    for threshold, train_policy, keep_if_sole in settings:
        banned = set()
        for value, count in counts.items():
            if count < threshold:
                continue
            in_train = value in train_vocab
            if train_policy == "unseen_only" and in_train:
                continue
            if train_policy == "seen_only" and not in_train:
                continue
            banned.add(value)

        rows = copy.deepcopy(rows0)
        changed_rows = 0
        dropped_values = 0
        dropped_examples = []
        for row in rows:
            if row["Relation"] != "awardWonBy":
                continue
            old = canonical_objects(row)
            if keep_if_sole and len(old) == 1:
                continue
            new = [value for value in old if normalize_string(value) not in banned]
            if new != old:
                changed_rows += 1
                dropped = [value for value in old if normalize_string(value) in banned]
                dropped_values += len(dropped)
                if len(dropped_examples) < 25:
                    dropped_examples.append({"SubjectEntity": row["SubjectEntity"], "dropped": dropped[:10]})
                row["ObjectEntities"] = new

        summary = evaluate_predictions(rows, gold)
        result = {
            "threshold": threshold,
            "train_policy": train_policy,
            "keep_if_sole": keep_if_sole,
            "banned_count": len(banned),
            "changed_rows": changed_rows,
            "dropped_values": dropped_values,
            "macro_f1": summary["*** All Relations ***"]["macro-f1"],
            "award_f1": summary["awardWonBy"]["macro-f1"],
            "award_p": summary["awardWonBy"]["macro-p"],
            "award_r": summary["awardWonBy"]["macro-r"],
            "dropped_examples": dropped_examples,
        }
        results.append(result)
        if best is None or result["macro_f1"] > best[0]["macro_f1"]:
            best = (result, rows, summary)

    report = {
        "input": str(args.input),
        "train": str(args.train),
        "gold": str(args.gold),
        "hypothesis": "Award values repeated across many predicted award rows and absent from released-train award recipients are more likely generic famous-name hallucinations.",
        "train_vocab_size": len(train_vocab),
        "best": best[0],
        "results": results,
    }
    report_path = args.output_dir / "award_train_vocab_frequency_prune_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(best[0], indent=2, ensure_ascii=False))
    print(f"Wrote {report_path}")

    if args.write_best:
        out = args.output_dir / "award_train_vocab_frequency_prune_best.jsonl"
        write_jsonl(out, best[1])
        out.with_suffix(".summary.json").write_text(json.dumps(best[2], indent=2, ensure_ascii=False) + "\n")
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
