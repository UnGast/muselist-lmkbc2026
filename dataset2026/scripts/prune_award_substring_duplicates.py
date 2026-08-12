#!/usr/bin/env python3
"""Prune same-row award aliases that are substrings of longer predictions."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from lmkbc_utils import ROOT, evaluate_predictions, normalize_string, read_jsonl, write_jsonl


TITLE_PREFIXES = {"king", "queen", "pope", "prince", "princess"}


def prune_values(values: list[str], mode: str) -> tuple[list[str], list[str]]:
    keys = [normalize_string(value) for value in values]
    key_set = set(keys)
    out: list[str] = []
    removed: list[str] = []
    for i, value in enumerate(values):
        key = keys[i]
        tokens = value.split()
        drop = False

        if mode in {"title", "title_or_single_suffix", "broad"} and tokens and tokens[0].lower() in TITLE_PREFIXES:
            bare = normalize_string(" ".join(tokens[1:]))
            if bare in key_set:
                drop = True

        if not drop and mode in {"single_suffix", "title_or_single_suffix"} and key:
            key_tokens = key.split()
            if len(key_tokens) == 1 and len(key) >= 4:
                for j, other in enumerate(keys):
                    if i == j:
                        continue
                    if other.endswith(" " + key):
                        drop = True
                        break

        if not drop and mode == "broad" and key:
            key_tokens = key.split()
            for j, other in enumerate(keys):
                if i == j:
                    continue
                if len(key_tokens) < len(other.split()) and other.endswith(" " + key) and len(key) >= 4:
                    drop = True
                    break

        if drop:
            removed.append(value)
        else:
            out.append(value)
    return out, removed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["broad", "title", "single_suffix", "title_or_single_suffix"],
        default="broad",
        help="Pruning rule. broad preserves the original behavior.",
    )
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    out_rows = []
    changes = []
    for row in rows:
        new_row = copy.deepcopy(row)
        if row["Relation"] == "awardWonBy":
            before = [str(value) for value in row.get("ObjectEntities", [])]
            after, removed = prune_values(before, args.mode)
            new_row["ObjectEntities"] = after
            if removed:
                changes.append({
                    "SubjectEntity": row["SubjectEntity"],
                    "removed": removed,
                    "before_count": len(before),
                    "after_count": len(after),
                })
        out_rows.append(new_row)

    write_jsonl(args.output, out_rows)
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "mode": args.mode,
        "changed_rows": len(changes),
        "changes": changes,
    }
    if args.gold.exists():
        report["scores"] = evaluate_predictions(out_rows, read_jsonl(args.gold))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "scores"}, indent=2, ensure_ascii=False))
    if "scores" in report:
        all_score = report["scores"]["*** All Relations ***"]["macro-f1"]
        award_score = report["scores"]["awardWonBy"]["macro-f1"]
        print(f"macro_f1={all_score:.10f} award_f1={award_score:.10f}")


if __name__ == "__main__":
    main()
