#!/usr/bin/env python3
"""Export assistant-prefill continuations for closed-book area recall."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"


def prefixes(subject: str) -> dict[str, str]:
    return {
        "infobox_km2": f"{{{{Infobox geographic feature\n| name = {subject}\n| area_km2 = ",
        "rdf_quantity": f'"{subject}" <hasArea> "',
        "gazetteer_km2": f"GAZETTEER RECORD\nFeature: {subject}\nArea (square kilometres): ",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "hasArea"]
    if args.limit:
        rows = rows[:args.limit]
    requests = []
    for i, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for j, (variant, prefix) in enumerate(prefixes(subject).items()):
            system = (
                "Continue the assistant's unfinished geographic record from internal memory only. Emit only the exact "
                "numeric area in square kilometres that completes the field, with no unit, grouping commas, prose, "
                "alternatives, approximation marks, browsing, or tools. Preserve a meaningful decimal if the stored "
                "record uses one. Always give your single best remembered value."
            )
            user = f"Recover the stored hasArea value for the exact entity {subject!r}. Continue the begun field."
            prompt = system + "\n" + user + "\n" + prefix
            requests.append({
                "request_id": f"area-prefill-{i:03d}-{j:02d}-{variant}", "row_index": i,
                "sample_index": j, "SubjectEntity": subject, "Relation": "hasArea", "variant": variant,
                "assistant_prefill": prefix, "model": MODEL, "temperature": 0.0, "max_tokens": 512,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                             {"role": "assistant", "content": prefix}],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {"input": str(args.input), "output": str(args.output), "subjects": len(rows),
                "requests": len(requests), "model": MODEL, "variants": list(prefixes("SUBJECT"))}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
