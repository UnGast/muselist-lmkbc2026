#!/usr/bin/env python3
"""Export iterative residual stock-listing recall after excluding all accepted listings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


SURFACES = {
    "regional_exchange_roster": "a regional exchange operator's issuer roster and delisting archive",
    "cross_listing_timeline": "the issuer's chronological listing and delisting history",
    "isin_market_chain": "the security's ISIN-to-market chain across every direct trading venue",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()

    rows = [
        row for row in read_jsonl(args.base)
        if row.get("Relation") == "companyTradesAtStockExchange"
    ]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        excluded = canonical_objects(row)
        for sample_index, (surface, cue) in enumerate(SURFACES.items()):
            system = (
                "Use internal pretrained memory only. Perform an iterative residual search for one additional public "
                "stock exchange on which the exact company had a direct ordinary-share or exchange-listed ADR "
                "listing, currently or historically. Every already recovered exchange is supplied and must be "
                "excluded. Regional exchanges count. OTC quotation, indexes, private markets, subsidiaries, and "
                "duplicate/renamed aliases of an excluded exchange do not count. Return valid JSON only as "
                '{"ObjectEntities":["canonical stock exchange"]}, or an empty list. Return at most one exchange. '
                "No browsing, tools, prose, guesses, or repetition of an excluded listing."
            )
            user = (
                f"Exact company: {subject}\n"
                f"Already recovered/excluded exchanges: {json.dumps(excluded, ensure_ascii=False)}\n"
                f"Residual memory surface: {cue}\n"
                "Recover the next distinct direct listing exchange, if specifically remembered."
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            requests.append({
                "request_id": f"stock-next-residual-{row_index:03d}-{surface}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "companyTradesAtStockExchange",
                "variant": surface,
                "excluded_exchanges": excluded,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(messages, sort_keys=True).encode()
                ).hexdigest(),
                "messages": messages,
            })

    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Iterative residual stock-listing recall after excluding all train-selected listings",
        "base": str(args.base),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "subjects": len(rows),
        "surfaces": list(SURFACES),
        "requests": len(requests),
        "model": args.model,
        "selection_rule_declared_before_inference": "append normalized exchange returned by at least 2 of 3 surfaces",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
