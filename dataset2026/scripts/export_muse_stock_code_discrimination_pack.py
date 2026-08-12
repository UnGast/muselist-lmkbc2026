#!/usr/bin/env python3
"""Export forced-choice discrimination among ticker-code claims and matched decoys."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


VIEWS = (
    "issuer securities table",
    "exchange historical symbol directory",
    "corporate-action listing history",
)


def split_code(code: str) -> tuple[str, str]:
    if ":" in code:
        return tuple(code.split(":", 1))  # type: ignore[return-value]
    if "." in code:
        ticker, suffix = code.rsplit(".", 1)
        return suffix, ticker
    return "CODE", code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decode-pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()

    unique = {}
    symbols_by_prefix = defaultdict(list)
    for row in read_jsonl(args.decode_pack):
        subject, code = str(row["SubjectEntity"]), str(row["listing_code"])
        unique.setdefault((subject, code), row)
        prefix, ticker = split_code(code)
        if ticker not in symbols_by_prefix[prefix]:
            symbols_by_prefix[prefix].append(ticker)

    requests = []
    for pair_index, ((subject, claimed), source) in enumerate(unique.items(), 1):
        prefix, ticker = split_code(claimed)
        decoy_tickers = [value for value in symbols_by_prefix[prefix] if value != ticker]
        for suffix in ("A", "B", "X"):
            synthetic = f"{ticker}{suffix}" if not ticker.endswith(suffix) else f"{ticker}Z"
            if synthetic not in decoy_tickers:
                decoy_tickers.append(synthetic)
        decoys = [f"{prefix}:{value}" for value in decoy_tickers[:2]]
        alternatives = [claimed, *decoys, "NONE"]
        for sample_index, view in enumerate(VIEWS):
            shift = sample_index % 3
            codes = alternatives[:3]
            codes = codes[shift:] + codes[:shift] + ["NONE"]
            system = (
                "Use internal pretrained securities-reference memory only. This is forced-choice discrimination, "
                "not claim verification: exactly one listed code may genuinely have denoted a direct public listing "
                "of the exact company, currently or historically, and the others are matched decoys; choose NONE if "
                "none is genuine. Ordinary shares and exchange-listed ADRs count; OTC quotations, indexes, and "
                "subsidiaries do not. Return valid JSON only as "
                '{"Choice":"exact code"}. No prose, browsing, tools, or reconstruction of a new code.'
            )
            user = (
                f"Exact company: {subject}\nIndependent record view: {view}\n"
                f"Choices: {json.dumps(codes)}\nWhich exact listed code belongs to this company?"
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            requests.append({
                "request_id": f"stock-code-discriminate-{pair_index:03d}-{sample_index}",
                "row_index": source["row_index"],
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "companyTradesAtStockExchange",
                "claimed_code": claimed,
                "choices": codes,
                "variant": view,
                "excluded_exchange": source.get("excluded_exchange", ""),
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(messages, sort_keys=True).encode()
                ).hexdigest(),
                "messages": messages,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Forced-choice company/ticker discrimination with matched decoys",
        "decode_pack": str(args.decode_pack),
        "output": str(args.output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "unique_pairs": len(unique),
        "views": list(VIEWS),
        "requests": len(requests),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
