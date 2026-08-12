#!/usr/bin/env python3
"""Export closed-book area-scale bracket classification prompt packs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


BRACKETS = [
    "under_0p01",
    "0p01_to_0p1",
    "0p1_to_1",
    "1_to_10",
    "10_to_50",
    "50_to_200",
    "200_to_500",
    "500_to_1000",
    "1000_to_5000",
    "5000_plus",
    "unknown",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def messages(subject: str, sample_index: int) -> list[dict[str, str]]:
    system = (
        "You are a closed-book geographic surface-area scale classifier. Use only internal knowledge, no web or lookup. "
        'Return valid JSON only with schema {"ObjectEntities":["bracket"]}. '
        "The bracket must be one of: "
        + ", ".join(BRACKETS)
        + ". Return unknown if unsure. Area is in square kilometers."
    )
    prompts = [
        (
            f"Geographic entity: {subject}\n"
            "Task: choose the most plausible total surface-area bracket in square kilometers for this exact entity. "
            "Do not output an exact area."
        ),
        (
            f"Classify the area scale from memory. SubjectEntity: {subject}\n"
            "Use the exact geographic entity, not a similarly named city or region. Return one bracket only."
        ),
        (
            f"For hasArea, estimate only the square-kilometer order-of-magnitude bracket for SubjectEntity: {subject}\n"
            "Avoid exact numbers; choose unknown if unfamiliar."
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

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "hasArea"]
    requests: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"area_scale:{row_index}:s{sample_index}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": "hasArea",
                    "current_predictions": canonical_objects(row),
                    "mode": "area_scale_bracket",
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
        "mode": "area_scale_bracket",
        "model": args.model,
        "output": str(args.output),
        "policy_intent": (
            "Use area-scale votes to prune current multi-value area candidates; boundary-aware policy keeps adjacent "
            "brackets near numeric bin boundaries and falls back to original if pruning would empty a row."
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
