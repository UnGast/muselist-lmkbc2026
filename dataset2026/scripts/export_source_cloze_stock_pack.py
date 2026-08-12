#!/usr/bin/env python3
"""Export source-form cloze prompts for company stock-exchange KBC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def cloze(subject: str, source_form: str) -> str:
    if source_form == "wikitext":
        return f"{{{{Infobox company\n| name = {subject}\n| traded_as = [MASK]\n}}}}"
    if source_form == "rdf":
        return f'# entity label: "{subject}"@en\nwd:COMPANY wdt:P414 wd:[MASK] .'
    return f"Shares of {subject} are publicly traded on [MASK]."


def messages(subject: str, source_form: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You complete a masked corporate source fragment using only memorized internal model knowledge. Do not "
                "browse, retrieve, use tools, infer from headquarters, or guess. Silently reconstruct the public stock "
                "exchange listing for the exact company, then output valid JSON only as "
                '{"ObjectEntities":["exchange"]}. Return canonical stock-exchange names, not ticker symbols, indices, '
                "countries, parent-company listings, or prose. Multiple exchanges are allowed only when independently "
                "remembered. Return an empty list if the company is private, unlisted, a non-listed subsidiary, or the "
                "exchange is not precisely remembered."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\nRelation: companyTradesAtStockExchange\nSource form: {source_form}\n"
                "Replace [MASK] internally, then return only the JSON answer.\n\n"
                f"{cloze(subject, source_form)}"
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-forms", default="wikitext,rdf,sentence")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=160)
    args = parser.parse_args()

    source_forms = [item.strip() for item in args.source_forms.split(",") if item.strip()]
    allowed = {"wikitext", "rdf", "sentence"}
    if not source_forms or any(item not in allowed for item in source_forms):
        raise SystemExit("Source forms must be a non-empty subset of wikitext,rdf,sentence")
    relation = "companyTradesAtStockExchange"
    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == relation][args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, start=1 + args.offset):
        for sample_index, source_form in enumerate(source_forms):
            subject = str(row["SubjectEntity"])
            requests.append({
                "request_id": f"{row_index:05d}-{sample_index:03d}-{relation}-{source_form}-{subject}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": relation,
                "source_form": source_form,
                "mode": "source_cloze_stock_exchange",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": messages(subject, source_form),
            })
    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "relation": relation,
        "source_forms": source_forms,
        "limit": args.limit,
        "offset": args.offset,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "subject_count": len(rows),
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests / {len(rows)} subjects to {args.output}")


if __name__ == "__main__":
    main()
