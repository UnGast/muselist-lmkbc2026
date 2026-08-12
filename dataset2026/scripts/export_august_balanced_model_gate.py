#!/usr/bin/env python3
"""Export a fixed first-10-per-relation August standalone-model gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import load_question_templates, read_jsonl, write_jsonl
from run_chat_experiment import make_messages


MODES = {
    "awardWonBy": "award_recall",
    "companyTradesAtStockExchange": "nullable_abstain",
    "countryLandBordersCountry": "definition",
    "hasArea": "area_precision_recall",
    "hasCapacity": "capacity_precision_recall",
    "personHasCityOfDeath": "deathcity_precision_recall",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--per-relation", type=int, default=10)
    parser.add_argument("--few-shot", type=int, default=2)
    args = parser.parse_args()

    train_rows = read_jsonl(args.train)
    train_by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        train_by_relation[str(row["Relation"])].append(row)
    selected: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(args.input):
        relation = str(row["Relation"])
        if relation in MODES and len(selected[relation]) < args.per_relation:
            selected[relation].append(row)
    missing = {relation: len(rows) for relation, rows in selected.items() if len(rows) != args.per_relation}
    if missing or set(selected) != set(MODES):
        raise SystemExit(f"Incomplete balanced selection: {missing}; relations={sorted(selected)}")

    templates = load_question_templates()
    requests = []
    row_index = 0
    for relation in MODES:
        mode = MODES[relation]
        for row in selected[relation]:
            row_index += 1
            messages = make_messages(
                row, mode, 0, templates, train_by_relation, args.few_shot, True
            )
            requests.append({
                "request_id": f"august-model-gate-{row_index:03d}-{relation}",
                "row_index": row_index,
                "sample_index": 0,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": relation,
                "mode": mode,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 4096 if relation != "awardWonBy" else 8192,
                "messages": messages,
            })
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Frozen first-10-per-relation standalone-model gate on the official August release.",
        "input": str(args.input),
        "train": str(args.train),
        "model": args.model,
        "per_relation": args.per_relation,
        "few_shot": args.few_shot,
        "modes": MODES,
        "requests": len(requests),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
