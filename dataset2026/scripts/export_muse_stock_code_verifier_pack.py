#!/usr/bin/env python3
"""Export independent company/listing-code verification calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


VIEWS = {
    "issuer_filing": "an issuer filing's securities-admitted-to-trading table",
    "exchange_directory": "the exchange operator's historical symbol directory",
    "corporate_action": "a corporate-action history covering listings, migrations, and delistings",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decode-pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()

    unique = {}
    for row in read_jsonl(args.decode_pack):
        key = (str(row["SubjectEntity"]), str(row["listing_code"]))
        unique.setdefault(key, row)

    requests = []
    for pair_index, ((subject, code), source) in enumerate(unique.items(), 1):
        for sample_index, (view, cue) in enumerate(VIEWS.items()):
            system = (
                "Act as a conservative securities-reference verifier using internal pretrained memory only. Decide "
                "whether the exact listing code genuinely denoted a direct public ordinary-share or exchange-listed "
                "ADR listing of the exact company, currently or historically. Reject invented codes, codes belonging "
                "to another issuer, OTC-only quotations, indexes, subsidiaries, and ambiguous prefixes. Return valid "
                'JSON only as {"Verified":true,"ObjectEntities":["canonical stock exchange"]} when verified, or '
                '{"Verified":false,"ObjectEntities":[]} otherwise. No prose, browsing, tools, or benefit of doubt.'
            )
            user = (
                f"Exact company: {subject}\nClaimed listing code: {code}\n"
                f"Independent record view: {cue}\nVerify this exact company-code association."
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            requests.append({
                "request_id": f"stock-code-verify-{pair_index:03d}-{view}",
                "row_index": source["row_index"],
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "companyTradesAtStockExchange",
                "listing_code": code,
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
        "purpose": "Independent verification of recalled company/listing-code pairs",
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
