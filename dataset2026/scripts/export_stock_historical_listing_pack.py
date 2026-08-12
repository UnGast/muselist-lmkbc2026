#!/usr/bin/env python3
"""Export closed-book stock historical-listing prompt packs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import read_jsonl, write_jsonl


SYSTEM = (
    "You are a closed-book knowledge-base construction system. Use only internal knowledge; "
    "no web and no retrieval. Return valid JSON only with this schema: "
    '{"ObjectEntities": ["answer 1", "answer 2"]}. '
    "Use an empty array when there is no known public stock-exchange listing."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def user_prompt(subject: str) -> str:
    return (
        f"SubjectEntity: {subject}\n"
        "Relation: companyTradesAtStockExchange\n"
        "Task: list stock exchanges where this company's shares have been publicly traded.\n"
        "Important scope rules:\n"
        "- Include historical or delisted exchanges if the company was publicly listed before acquisition, "
        "bankruptcy, privatization, or name change.\n"
        "- Include local exchange names such as Toronto Stock Exchange, London Stock Exchange, "
        "New York Stock Exchange, NASDAQ, Australian Securities Exchange, Borsa Italiana, "
        "Euronext Paris, Bursa Malaysia, and similar official exchange names.\n"
        "- Do not output ticker symbols, countries, market segments, over-the-counter boards, "
        "or generic words like stock market.\n"
        "- If the subject is private, a subsidiary, a brand, a government institution, "
        "or you only know a parent company listing, return an empty list.\n"
        "- Prefer precision: return an exchange only if you remember this exact company being listed there.\n"
        "Output JSON only.\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--baseline-empty-only",
        type=Path,
        help="Export only subjects whose matching baseline prediction has an empty ObjectEntities list.",
    )
    args = parser.parse_args()

    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "companyTradesAtStockExchange"]
    if args.baseline_empty_only:
        empty = {
            str(row["SubjectEntity"])
            for row in read_jsonl(args.baseline_empty_only)
            if row.get("Relation") == "companyTradesAtStockExchange" and not row.get("ObjectEntities")
        }
        rows = [row for row in rows if str(row["SubjectEntity"]) in empty]
    requests: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows, start=1):
        for sample_index in range(args.samples):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-companyTradesAtStockExchange-{row['SubjectEntity']}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": "companyTradesAtStockExchange",
                    "mode": "stock_empty_historical_listing",
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user_prompt(row["SubjectEntity"])},
                    ],
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "mode": "stock_empty_historical_listing",
        "relation": "companyTradesAtStockExchange",
        "samples": args.samples,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "source_rows": len(rows),
        "request_count": len(requests),
        "baseline_empty_only": str(args.baseline_empty_only) if args.baseline_empty_only else None,
        "sha256": {"output": sha256(args.output)},
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "rows": len(rows), "requests": len(requests)}, indent=2))


if __name__ == "__main__":
    main()
