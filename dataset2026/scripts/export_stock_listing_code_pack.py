#!/usr/bin/env python3
"""Export closed-book ticker/MIC intermediate-representation stock probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"
ROUTES = {
    "ticker_prefix": (
        "Silently reconstruct the company's primary quoted ticker exactly as an investor page writes it, including "
        "an exchange prefix or suffix (for example EXCHANGE:TICKER or TICKER.SUFFIX). Decode only that listing code "
        "into the canonical exchange name. Do not output the ticker."
    ),
    "mic_code": (
        "Silently recall the ISO 10383 market identifier code (MIC) or closest exchange code attached to the "
        "company's primary equity listing. Expand that code into the canonical stock-exchange name."
    ),
    "quote_header": (
        "Use visual token memory: imagine the compact quote header on the company's investor-relations page, where "
        "the logo, share price, ticker, and exchange label occur together. Read the exchange label from that internal "
        "header and return its canonical name."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--routes", default=",".join(ROUTES))
    args = parser.parse_args()
    route_names = [value.strip() for value in args.routes.split(",") if value.strip()]
    if not route_names or any(value not in ROUTES for value in route_names):
        raise SystemExit(f"--routes must be a non-empty subset of {','.join(ROUTES)}")
    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "companyTradesAtStockExchange"]
    if args.limit:
        rows = rows[: args.limit]
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, route in enumerate(route_names):
            instruction = ROUTES[route]
            system = (
                "You recover a company's primary stock exchange through a closed-book listing-code memory cue. Use "
                "internal model knowledge only; no tools, browsing, retrieval, or inference merely from headquarters. "
                "Resolve the exact company and distinguish an operating company from similarly named funds or parents. "
                'Return valid JSON only as {"ObjectEntities":["canonical stock exchange"]}, or an empty list if the '
                "specific primary listing is not recalled. Do not return tickers, indices, countries, or prose."
            )
            user = (
                f"Exact company: {subject}\nRelation: companyTradesAtStockExchange\nMemory route: {instruction}\n"
                "Return one primary public stock exchange only. If the company is private, defunct without a recalled "
                "listing, or ambiguous, abstain."
            )
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"stock-listing-code-{row_index:03d}-{sample_index:02d}-{route}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "companyTradesAtStockExchange",
                "mode": "stock_listing_code_recall",
                "listing_code_route": route,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 4096,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    write_jsonl(args.output, requests)
    result = {
        "purpose": "Released-train-only ticker/MIC intermediate-representation stock-exchange gate.",
        "input": str(args.input), "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "routes": route_names, "subjects": len(rows), "requests": len(requests), "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
