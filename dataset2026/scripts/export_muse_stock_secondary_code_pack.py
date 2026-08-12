#!/usr/bin/env python3
"""Export released-train probes for secondary exchange-qualified ticker codes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


SURFACES = {
    "annual_report": "the share-information table in the issuer's annual report",
    "quote_vendor": "a quote vendor's roster of exchange-qualified symbols",
    "security_master": "a security master containing historical and current direct listings",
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
        known = canonical_objects(row)
        excluded = known[0] if known else "NONE"
        for sample_index, (surface, cue) in enumerate(SURFACES.items()):
            system = (
                "Use internal pretrained memory only. Reconstruct exchange-qualified ticker codes, not exchange "
                "names. Find genuine direct ordinary-share or exchange-listed ADR listings for the exact company, "
                "excluding the supplied known exchange. Historical listings count. Do not include indexes, OTC "
                "quotations, private markets, subsidiaries, or the excluded exchange. Return valid JSON only as "
                '{"ListingCodes":["EXCHANGE:TICKER"]}, with at most three codes, or an empty list. No prose, '
                "browsing, tools, or guessed codes. Preserve the exchange prefix or suffix used by the source."
            )
            user = (
                f"Exact company: {subject}\nKnown/excluded exchange: {excluded}\n"
                f"Memory surface: {cue}\nRecover secondary or historical exchange-qualified ticker codes."
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            requests.append({
                "request_id": f"stock-secondary-code-{row_index:03d}-{surface}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "companyTradesAtStockExchange",
                "variant": surface,
                "excluded_exchange": excluded,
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
        "purpose": "Secondary-listing ticker-code intermediate representation gate",
        "base": str(args.base),
        "output": str(args.output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "subjects": len(rows),
        "surfaces": list(SURFACES),
        "requests": len(requests),
        "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
