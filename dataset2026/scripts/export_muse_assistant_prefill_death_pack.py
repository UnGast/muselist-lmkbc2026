#!/usr/bin/env python3
"""Export assistant-prefill continuations for person death-city recall."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def prefixes(subject: str) -> dict[str, str]:
    return {
        "infobox_prefill": f"{{{{Infobox person\n| name = {subject}\n| death_place = ",
        "rdf_prefill": f'"{subject}" <placeOfDeath> "',
        "sentence_prefill": f"{subject} died in ",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "personHasCityOfDeath"]
    if args.limit:
        rows = rows[:args.limit]
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, (variant, prefix) in enumerate(prefixes(subject).items()):
            system = (
                "Continue the assistant's unfinished biographical record from internal memory only. No browsing, "
                "tools, search, explanation, alternatives, or uncertainty discussion. Emit only one canonical city, "
                "town, or municipality that immediately completes the death-place field, plus minimum closing "
                "punctuation. Never emit a hospital, district, region, country, or an empty field; give the enclosing "
                "municipality and your single best remembered answer."
            )
            user = f"Recover the personHasCityOfDeath value for the exact person {subject!r}. Continue the field already begun."
            prompt = system + "\n" + user + "\n" + prefix
            requests.append({"request_id": f"death-prefill-{row_index:03d}-{sample_index:02d}-{variant}",
                             "row_index": row_index, "sample_index": sample_index, "SubjectEntity": subject,
                             "Relation": "personHasCityOfDeath", "variant": variant, "assistant_prefill": prefix,
                             "model": args.model, "temperature": 0.0, "max_tokens": 1024,
                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                             "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                          {"role": "assistant", "content": prefix}]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {"purpose": "Released-train assistant-prefill death-city decoding gate", "input": str(args.input),
                "output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "subjects": len(rows), "requests": len(requests), "model": args.model,
                "variants": list(prefixes("SUBJECT"))}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
