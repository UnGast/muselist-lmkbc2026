#!/usr/bin/env python3
"""Apply a pre-frozen hasArea choice-logprob feature threshold without labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from crossfit_logprob_abstention import answer_token_features
from evaluate_area_choice_logprob_features import apply
from evaluate_capacity_choice_logprob_gate import decision_logprob, key, strict_choice
from lmkbc_utils import read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--feature", required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite: {args.output}")

    evidence = {}
    for row in read_jsonl(args.responses):
        choice = strict_choice(row)
        features = answer_token_features(row, choice) or {}
        features["decision_logprob"] = decision_logprob(row)
        evidence[key(row)] = {"choice": choice, "features": features}
    if args.feature not in {"decision_logprob", "answer_first_logprob", "answer_mean_logprob",
                            "answer_min_logprob", "answer_mean_margin", "answer_min_margin"}:
        raise SystemExit(f"Unsupported feature: {args.feature}")
    if not math.isfinite(args.threshold):
        raise SystemExit("Threshold must be finite")

    rows, changed = apply(read_jsonl(args.baseline), evidence, args.feature, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    report = {
        "purpose": "label-free application of a train-frozen hasArea logprob gate",
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "feature": args.feature,
        "threshold": args.threshold,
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
