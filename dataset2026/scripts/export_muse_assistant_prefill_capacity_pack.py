#!/usr/bin/env python3
"""Export assistant-prefill continuations for closed-book capacity recall."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"


def prefixes(subject: str) -> dict[str, str]:
    return {
        "infobox_prefill": f"{{{{Infobox venue\n| name = {subject}\n| capacity = ",
        "rdf_prefill": f'"{subject}" <hasCapacity> "',
        "record_prefill": f"VENUE RECORD\nName: {subject}\nOfficial spectator capacity: ",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "hasCapacity"]
    if args.limit:
        rows = rows[:args.limit]
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, (variant, prefix) in enumerate(prefixes(subject).items()):
            system = (
                "Continue the assistant's unfinished factual record from internal memory only. No browsing, tools, "
                "search, explanation, uncertainty discussion, or alternate values. Emit only the single numeric value "
                "that immediately completes the field, followed by the minimum closing punctuation. You must emit your "
                "single best remembered value even when uncertain; never emit an empty field or alternatives."
            )
            user = f"Recover the stored hasCapacity value for the exact venue {subject!r}. Continue the field already begun."
            prompt = system + "\n" + user + "\n" + prefix
            requests.append({
                "request_id": f"capacity-prefill-{row_index:03d}-{sample_index:02d}-{variant}",
                "row_index": row_index, "sample_index": sample_index,
                "SubjectEntity": subject, "Relation": "hasCapacity", "variant": variant,
                "assistant_prefill": prefix, "model": args.model, "temperature": 0.0, "max_tokens": 256,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                             {"role": "assistant", "content": prefix}],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {"purpose": "Released-train assistant-prefill capacity decoding gate", "input": str(args.input),
                "output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "subjects": len(rows), "requests": len(requests), "model": args.model,
                "variants": list(prefixes("SUBJECT"))}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
