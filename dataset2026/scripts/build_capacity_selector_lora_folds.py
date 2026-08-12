#!/usr/bin/env python3
"""Build fold-safe LoRA data for choosing between two Muse capacity candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, parse_float, read_jsonl, write_jsonl


SYSTEM = (
    "Decide whether the direct Muse value or its alternative is the exact normal spectator/event capacity. "
    "Use venue-specific knowledge, not generic scale. Reply with only DIRECT or ALTERNATIVE."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value: Any) -> str | None:
    parsed = parse_float(value)
    return f"{parsed:.12g}" if parsed is not None else None


def messages(subject: str, direct: str, alternative: str, answer: str | None = None) -> list[dict[str, str]]:
    result = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                f"Venue: {subject}\nDirect Muse value: {direct}\nAlternative recalled value: {alternative}\n"
                "Which value is the exact normal capacity? Reply only DIRECT or ALTERNATIVE."
            ),
        },
    ]
    if answer is not None:
        result.append({"role": "assistant", "content": answer})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--model", required=True)
    parser.add_argument("--positive-repeat", type=int, default=10)
    args = parser.parse_args()

    gold = {
        (str(row["SubjectEntity"]), str(row["Relation"])): number(canonical_objects(row)[0])
        for row in read_jsonl(args.gold)
        if row.get("Relation") == "hasCapacity" and canonical_objects(row)
    }
    examples = []
    for source_index, row in enumerate(read_jsonl(args.audit)):
        direct = number((row.get("final") or [None])[0])
        alternative = number((row.get("ranked_alternatives") or [None])[0])
        if direct is None or alternative is None or direct == alternative:
            continue
        subject = str(row["SubjectEntity"])
        target = gold.get((subject, "hasCapacity"))
        # When neither candidate is gold, preserving Muse's direct answer is the
        # only action that cannot introduce additional selector churn.
        preferred = alternative if target == alternative and target != direct else direct
        examples.append({
            "source_index": source_index,
            "SubjectEntity": subject,
            "Relation": "hasCapacity",
            "direct": direct,
            "alternative": alternative,
            "gold": target,
            "preferred": preferred,
            "fold": source_index % args.folds,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "examples.audit.jsonl", examples)
    for fold in range(args.folds):
        fold_dir = args.output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_rows = []
        valid_rows = []
        inference = []
        for item in examples:
            heldout = item["fold"] == fold
            answer = "ALTERNATIVE" if item["preferred"] == item["alternative"] else "DIRECT"
            supervised = [{"messages": messages(item["SubjectEntity"], item["direct"], item["alternative"], answer)}]
            if heldout:
                valid_rows.extend(supervised)
                inference.append({
                    "request_id": f"capacity-selector-fold{fold}-{item['source_index']:03d}",
                    "row_index": item["source_index"],
                    "sample_index": 0,
                    "SubjectEntity": item["SubjectEntity"],
                    "Relation": "hasCapacity",
                    "mode": "lora_capacity_candidate_selector",
                    "direct": item["direct"],
                    "alternative": item["alternative"],
                    "model": args.model,
                    "temperature": 0.0,
                    "max_tokens": 4,
                    "messages": messages(item["SubjectEntity"], item["direct"], item["alternative"]),
                })
            else:
                repeats = args.positive_repeat if answer == "ALTERNATIVE" else 1
                train_rows.extend(supervised * repeats)
        write_jsonl(fold_dir / "train.jsonl", train_rows)
        write_jsonl(fold_dir / "valid.jsonl", valid_rows)
        write_jsonl(fold_dir / "test.jsonl", valid_rows)
        write_jsonl(fold_dir / "inference.pack.jsonl", inference)

    report = {
        "purpose": "Five-fold released-train LoRA selector gate over Muse-generated candidates.",
        "audit": str(args.audit),
        "audit_sha256": sha256(args.audit),
        "gold": str(args.gold),
        "gold_sha256": sha256(args.gold),
        "model": args.model,
        "folds": args.folds,
        "candidate_rows": len(examples),
        "alternative_is_gold": sum(item["gold"] == item["alternative"] and item["gold"] != item["direct"] for item in examples),
        "direct_is_gold": sum(item["gold"] == item["direct"] for item in examples),
        "neither_is_gold": sum(item["gold"] not in {item["direct"], item["alternative"]} for item in examples),
        "labels": "DIRECT or ALTERNATIVE; no positional labels.",
        "positive_repeat": args.positive_repeat,
        "neither_policy": "Prefer the original Muse direct value.",
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
