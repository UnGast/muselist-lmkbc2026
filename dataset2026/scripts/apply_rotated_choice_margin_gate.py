#!/usr/bin/env python3
"""Apply a frozen rotated-choice answer-margin/support policy without labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from crossfit_logprob_abstention import answer_token_features
from evaluate_area_rotated_margin_crossfit import apply
from evaluate_capacity_choice_logprob_gate import key, strict_choice
from lmkbc_utils import read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, nargs="+", required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--feature", default="answer_mean_margin")
    parser.add_argument("--support", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite: {args.output}")
    evidence = defaultdict(list)
    for path in args.responses:
        for row in read_jsonl(path):
            if row.get("Relation") != args.relation:
                continue
            choice = strict_choice(row)
            features = answer_token_features(row, choice) or {}
            margin = float(features.get(args.feature, math.nan))
            evidence[key(row)].append((choice, margin))
    rows, changed = apply(read_jsonl(args.baseline), evidence, args.threshold, args.support)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    report = {
        "purpose": "label-free application of train-frozen rotated choice margin/support gate",
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "responses": [{"path": str(path), "sha256": sha256(path)} for path in args.responses],
        "relation": args.relation,
        "threshold": args.threshold,
        "feature": args.feature,
        "support": args.support,
        "changed_rows": changed,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
