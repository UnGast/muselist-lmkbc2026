#!/usr/bin/env python3
"""Export source-form completion prompts for award-recipient KBC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


SOURCE_FORMS = ("rdf", "sparql", "list_page")


def fragment(award: str, source_form: str) -> str:
    if source_form == "rdf":
        return (
            f'# award label: "{award}"@en\n'
            "# Complete remembered subject labels for matching award-received statements:\n"
            "wd:[RECIPIENT] wdt:P166 wd:AWARD ."
        )
    if source_form == "sparql":
        return (
            "SELECT ?recipientLabel WHERE {\n"
            "  ?recipient wdt:P166 wd:AWARD .\n"
            '  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }\n'
            "}\n"
            f'# wd:AWARD has English label "{award}".\n'
            "# Complete the remembered ?recipientLabel result cells."
        )
    return f"= {award} =\n== Recipients ==\n* [RECIPIENT]\n* [RECIPIENT]\n..."


def messages(award: str, source_form: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You complete a masked award-recipient source fragment using only memorized internal model knowledge. "
                "Do not browse, retrieve, use tools, infer recipients from fame, or silently substitute a related "
                "award. Return valid JSON only as {\"ObjectEntities\":[\"recipient\"]}. Include only people or "
                "organizations that directly received the exact named award. Exclude nominees, presenters, jury "
                "members, institutions merely associated with the award, years, categories, explanations, and "
                "duplicate aliases. Use canonical concise English names. Prefer precision, but return every recipient "
                "you specifically remember from this source form; return an empty list if none are remembered."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {award}\nRelation: awardWonBy\nSource form: {source_form}\n"
                "Complete the recipient slots internally, then return only the JSON answer.\n\n"
                f"{fragment(award, source_form)}"
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-forms", default=",".join(SOURCE_FORMS))
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    source_forms = [item.strip() for item in args.source_forms.split(",") if item.strip()]
    if not source_forms or any(item not in SOURCE_FORMS for item in source_forms):
        raise SystemExit(f"Source forms must be a non-empty subset of {','.join(SOURCE_FORMS)}")

    relation = "awardWonBy"
    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == relation]
    requests = []
    for row_index, row in enumerate(rows, start=1):
        award = str(row["SubjectEntity"])
        for sample_index, source_form in enumerate(source_forms):
            requests.append(
                {
                    "request_id": f"{row_index:05d}-{sample_index:03d}-{relation}-{source_form}-{award}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": award,
                    "Relation": relation,
                    "source_form": source_form,
                    "mode": "source_cloze_award_recipient",
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": messages(award, source_form),
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "relation": relation,
        "source_forms": source_forms,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "award_rows": len(rows),
        "request_count": len(requests),
        "guardrail": (
            "Released train only; same closed-book Gemma model; no retrieval, external facts, fine-tuning, "
            "additional neural model, or provider fallback."
        ),
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(requests)} requests for {len(rows)} awards to {args.output}")


if __name__ == "__main__":
    main()
