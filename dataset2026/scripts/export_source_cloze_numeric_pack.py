#!/usr/bin/env python3
"""Export source-form cloze prompts for closed-book numeric KBC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


PROPERTY = {"hasArea": "P2046", "hasCapacity": "P1083"}
UNIT = {"hasArea": "square kilometres", "hasCapacity": "spectators"}
FIELD = {"hasArea": "area_km2", "hasCapacity": "capacity"}


def cloze(subject: str, relation: str, source_form: str) -> str:
    if source_form == "wikitext":
        return f"{{{{Infobox\n| name = {subject}\n| {FIELD[relation]} = [MASK]\n}}}}"
    if source_form == "rdf":
        return (
            f'# entity label: "{subject}"@en\n'
            f"wd:ENTITY wdt:{PROPERTY[relation]} \"[MASK]\"^^xsd:decimal ."
        )
    return f"{subject} has a listed {FIELD[relation].replace('_', ' ')} of [MASK] {UNIT[relation]}."


def messages(subject: str, relation: str, source_form: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You complete a masked source fragment using only memorized internal model knowledge. Do not browse, "
                "retrieve, use tools, estimate, or infer from category. Silently reconstruct the most likely original "
                "numeric field value for the exact entity. Then output valid JSON only as "
                '{"ObjectEntities":["value"]}. Return an empty list if the exact source-like value is not remembered. '
                "Do not output units, commas, ranges, prose, or multiple guesses."
            ),
        },
        {
            "role": "user",
            "content": (
                f"SubjectEntity: {subject}\nRelation: {relation}\nSource form: {source_form}\n"
                "Replace [MASK] internally, then return only the JSON answer.\n\n"
                f"{cloze(subject, relation, source_form)}"
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=sorted(PROPERTY), required=True)
    parser.add_argument("--source-forms", default="wikitext,rdf,sentence")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    source_forms = [item.strip() for item in args.source_forms.split(",") if item.strip()]
    allowed = {"wikitext", "rdf", "sentence"}
    if not source_forms or any(item not in allowed for item in source_forms):
        raise SystemExit("Source forms must be a non-empty subset of wikitext,rdf,sentence")
    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == args.relation][args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    requests = []
    for row_index, row in enumerate(rows, start=1 + args.offset):
        for sample_index, source_form in enumerate(source_forms):
            subject = str(row["SubjectEntity"])
            requests.append({
                "request_id": f"{row_index:05d}-{sample_index:03d}-{args.relation}-{source_form}-{subject}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": args.relation,
                "source_form": source_form,
                "mode": "source_cloze_numeric",
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": messages(subject, args.relation, source_form),
            })
    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "output": str(args.output),
        "relation": args.relation,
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
