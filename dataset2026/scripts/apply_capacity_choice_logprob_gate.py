#!/usr/bin/env python3
"""Apply a frozen confidence threshold to strict in-pool capacity choices."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from evaluate_capacity_choice_logprob_gate import decision_logprob, key, strict_choice
from lmkbc_utils import canonical_objects, evaluate_predictions, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()
    base = read_jsonl(args.base)
    responses = read_jsonl(args.responses)
    evidence = {
        key(row): {"choice": strict_choice(row), "decision_logprob": decision_logprob(row)}
        for row in responses
    }
    candidate = deepcopy(base)
    changes = []
    for row in candidate:
        item = evidence.get(key(row))
        if not item or not item["choice"] or item["decision_logprob"] is None:
            continue
        if item["decision_logprob"] < args.threshold:
            continue
        old = canonical_objects(row)
        if old != item["choice"]:
            row["ObjectEntities"] = item["choice"]
            changes.append({
                "SubjectEntity": row["SubjectEntity"],
                "old": old,
                "new": item["choice"],
                "decision_logprob": item["decision_logprob"],
            })
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "predictions.jsonl"
    write_jsonl(output, candidate)
    report: dict[str, Any] = {
        "base": str(args.base),
        "responses": str(args.responses),
        "threshold": args.threshold,
        "responses_with_logprobs": sum(row.get("logprobs") is not None for row in responses),
        "strict_nonempty_choices": sum(bool(item["choice"]) for item in evidence.values()),
        "changed_rows": len(changes),
        "changes": changes,
        "sha256": {"base": sha256(args.base), "responses": sha256(args.responses), "predictions": sha256(output)},
    }
    if args.gold:
        summary = evaluate_predictions(candidate, read_jsonl(args.gold))
        report["score"] = summary
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({
        "changed_rows": len(changes),
        "prediction_sha256": sha256(output),
        "report_sha256": sha256(report_path),
        "overall_macro_f1": (report.get("score") or {}).get("*** All Relations ***", {}).get("macro-f1"),
        "capacity_f1": (report.get("score") or {}).get("hasCapacity", {}).get("macro-f1"),
    }, indent=2))


if __name__ == "__main__":
    main()
