#!/usr/bin/env python3
"""Export assistant-prefill continuations for exact award-recipient ledgers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def variants(subject: str) -> dict[str, tuple[str, str]]:
    return {
        "wikitext_ledger": (
            "Continue the unfinished recipients section with one direct recipient per bullet. Do not emit years.",
            f"== {subject}: Recipients ==\n* ",
        ),
        "tsv_ledger": (
            "Continue the unfinished archival table with one award year and direct recipient per row, tab-separated. "
            "Use the exact award's complete remembered history.",
            f"award\tyear\trecipient\n{subject}\t",
        ),
        "json_ledger": (
            "Continue the unfinished JSON array with direct recipient names only. Produce valid JSON and close the array.",
            f'{{"award": {json.dumps(subject, ensure_ascii=False)}, "recipients": ["',
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--variants", default="", help="Comma-separated variant names; default exports all.")
    parser.add_argument("--samples", type=int, default=1, help="Independent samples per selected syntax.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.input) if row.get("Relation") == "awardWonBy"]
    if args.limit:
        rows = rows[: args.limit]
    requests = []
    selected = [value.strip() for value in args.variants.split(",") if value.strip()]
    unknown = set(selected) - set(variants("SUBJECT"))
    if unknown:
        raise SystemExit(f"Unknown variants: {sorted(unknown)}")
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        available = variants(subject)
        chosen = selected or list(available)
        for syntax_index, variant in enumerate(chosen):
          for repeat in range(args.samples):
            instruction, prefix = available[variant]
            sample_index = syntax_index * args.samples + repeat
            output_variant = variant if args.samples == 1 else f"{variant}_s{repeat:02d}"
            system = (
                "Continue the assistant's unfinished award archive from internal memory only. No browsing, tools, "
                "search, explanation, nominees, presenters, jurors, related awards, or invented placeholders. Resolve "
                "the exact named award and emit only entities that directly received it. Recipients may be people, "
                "organizations, teams, or works. Continue the supplied syntax rather than restarting it."
            )
            user = f"Exact award: {subject}\nRelation: awardWonBy\n{instruction}"
            prompt = system + "\n" + user + "\n" + prefix
            requests.append(
                {
                    "request_id": f"award-prefill-{row_index:03d}-{sample_index:02d}-{variant}",
                    "row_index": row_index,
                    "sample_index": sample_index,
                    "SubjectEntity": subject,
                    "Relation": "awardWonBy",
                    "variant": output_variant,
                    "syntax": variant,
                    "assistant_prefill": prefix,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": 4096,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": prefix},
                    ],
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Released-train assistant-prefill award ledger gate",
        "input": str(args.input),
        "output": str(args.output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "subjects": len(rows),
        "requests": len(requests),
        "model": args.model,
        "variants": selected or list(variants("SUBJECT")),
        "samples_per_variant": args.samples,
        "temperature": args.temperature,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
