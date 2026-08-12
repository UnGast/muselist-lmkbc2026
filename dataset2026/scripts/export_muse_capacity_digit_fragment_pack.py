#!/usr/bin/env python3
"""Export closed-book capacity prompts that recall overlapping digit fragments."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


VARIANTS = ("leading", "trailing", "grouped")


def messages(subject: str, variant: str) -> list[dict[str, str]]:
    common = (
        "Use only internal pretrained memory; do not browse, retrieve, estimate from venue type, or use tools. "
        "The target is the exact maximum spectator capacity stored for the exact venue (Wikidata P1083-like), "
        "not attendance, an approximate rounded figure, a year, or another same-named venue. "
        "Act as a damaged-record recovery clerk: retrieve only the requested character fragment, not the whole answer. "
        "If that exact fragment is not specifically remembered, output EMPTY. Output one line only."
    )
    if variant == "leading":
        task = (
            "Recover the decimal digit count D and the first two digits H of the comma-free capacity record. "
            "For a four-digit value H overlaps its thousands and hundreds digits; for a five-digit value H is its "
            "first two digits. Format exactly D=<digit>;H=<two digits>, or EMPTY."
        )
    elif variant == "trailing":
        task = (
            "Recover the decimal digit count D and final three digits T of the comma-free capacity record, preserving "
            "leading zeroes inside T. Format exactly D=<digit>;T=<three digits>, or EMPTY."
        )
    else:
        task = (
            "Recall the original capacity field as comma-grouped character cells, but never print it as an ordinary "
            "number. For four digits use G=<one digit>|<three digits>; for five digits use G=<two digits>|<three digits>; "
            "for six digits use G=<three digits>|<three digits>. Format exactly that way, or EMPTY."
        )
    return [
        {"role": "system", "content": common},
        {"role": "user", "content": f"Venue record: {subject}\n{task}"},
    ]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subjects-from", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--model", default="meta/muse-glimmer-30b")
    p.add_argument("--max-tokens", type=int, default=256)
    a = p.parse_args()
    subjects = [r["SubjectEntity"] for r in read_jsonl(a.subjects_from) if r.get("Relation") == "hasCapacity"][:a.limit]
    rows = []
    for i, subject in enumerate(subjects, 1):
        for j, variant in enumerate(VARIANTS):
            msgs = messages(subject, variant)
            digest = hashlib.sha256(json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            rows.append({
                "request_id": f"capacity-fragment-{i:03d}-{variant}", "row_index": i, "sample_index": j,
                "SubjectEntity": subject, "Relation": "hasCapacity", "variant": variant,
                "model": a.model, "temperature": 0.0, "max_tokens": a.max_tokens,
                "prompt_sha256": digest, "messages": msgs,
            })
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(a.output, rows)
    manifest = {"subjects_from": str(a.subjects_from), "subjects": len(subjects), "variants": list(VARIANTS),
                "requests": len(rows), "model": a.model, "temperature": 0.0, "max_tokens": a.max_tokens}
    a.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
