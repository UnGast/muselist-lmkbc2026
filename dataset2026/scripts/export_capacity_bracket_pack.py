#!/usr/bin/env python3
"""Export closed-book capacity bracket classification prompt packs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


BRACKETS = [
    "small_under_1000",
    "low_1000_4999",
    "mid_5000_9999",
    "large_10000_19999",
    "major_20000_39999",
    "huge_40000_plus",
    "unknown",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def messages(subject: str, sample_index: int) -> list[dict[str, str]]:
    system = (
        "You are a closed-book venue capacity scale classifier. Use only internal knowledge, no web or lookup. "
        'Return valid JSON only with schema {"ObjectEntities":["bracket"]}. '
        "The bracket must be one of: "
        + ", ".join(BRACKETS)
        + ". Return unknown if unsure."
    )
    prompts = [
        (
            f"Venue: {subject}\n"
            "Task: choose the most plausible normal spectator/event capacity bracket for this exact venue. "
            "Do not output an exact capacity."
        ),
        (
            f"Classify the listed capacity scale of this venue from memory. Venue: {subject}\n"
            "Use location words only to disambiguate. Return one bracket only."
        ),
        (
            f"For hasCapacity, estimate only the order-of-magnitude bracket for SubjectEntity: {subject}\n"
            "Avoid guessing exact numbers; choose unknown if the venue is unfamiliar."
        ),
    ]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": prompts[sample_index % len(prompts)]},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--baseline", default="")
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "hasCapacity"]
    requests: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"capacity_bracket:{row_index}:s{sample_index}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": "hasCapacity",
                    "current_predictions": canonical_objects(row),
                    "mode": "capacity_bracket_scale",
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": messages(row["SubjectEntity"], sample_index),
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "baseline": args.baseline,
        "brackets": BRACKETS,
        "input": str(args.input),
        "max_tokens": args.max_tokens,
        "mode": "capacity_bracket_scale",
        "model": args.model,
        "output": str(args.output),
        "policy_intent": (
            "Use bracket votes only to prune current multi-value capacity candidates when values span bracket classes; "
            "keep original if signal absent or pruning would empty row."
        ),
        "request_count": len(requests),
        "samples": args.samples,
        "temperature": args.temperature,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "output_sha256": sha256(args.output),
                "manifest": str(manifest_path),
                "manifest_sha256": sha256(manifest_path),
                "request_count": len(requests),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
