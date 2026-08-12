#!/usr/bin/env python3
"""Evaluate fold-wise LoRA candidate-selector responses on released train."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses_final_json import raw_content
from lmkbc_utils import evaluate_matching_predictions, prediction_row, read_jsonl, write_jsonl


CHOICE = re.compile(r"\b(DIRECT|ALTERNATIVE)\b", re.IGNORECASE)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    choices = {}
    parse_errors = []
    for path in args.responses:
        for row in read_jsonl(path):
            match = CHOICE.search(raw_content(row))
            key = (str(row["SubjectEntity"]), str(row["Relation"]))
            if not match:
                parse_errors.append(str(row.get("request_id")))
                continue
            choice = match.group(1).upper()
            choices[key] = str(row["direct"] if choice == "DIRECT" else row["alternative"])

    baseline = read_jsonl(args.baseline)
    selected = []
    changed = 0
    for row in baseline:
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        if key in choices:
            values = [choices[key]]
            if row.get("ObjectEntities") != values:
                changed += 1
            selected.append(prediction_row(row, values))
        else:
            selected.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "crossfit.predictions.jsonl"
    write_jsonl(output, selected)
    baseline_summary = evaluate_matching_predictions(baseline, read_jsonl(args.gold))["hasCapacity"]
    selected_summary = evaluate_matching_predictions(selected, read_jsonl(args.gold))["hasCapacity"]
    report = {
        "purpose": "Five-fold released-train evaluation of a LoRA selector; each row is predicted by an adapter not trained on that row.",
        "responses": [{"path": str(path), "sha256": sha256(path)} for path in args.responses],
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "output": str(output),
        "output_sha256": sha256(output),
        "response_choices": len(choices),
        "changed_rows": changed,
        "parse_errors": parse_errors,
        "baseline_metrics": baseline_summary,
        "crossfit": selected_summary,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
