#!/usr/bin/env python3
"""Export independent digit/checksum probes for closed-book venue capacities."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


MODEL = "meta/muse-glimmer-30b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "hasCapacity"]
    if args.limit:
        rows = rows[:args.limit]
    requests = []
    probes = {
        "full_digits": (
            "Act as the venue registrar's exact-number transcription specialist. From internal memory only, emit the "
            "official spectator capacity as one ungrouped integer. No prose, approximation, alternatives, or browsing."
        ),
        "digit_signature": (
            "Act as a forensic digit auditor. From internal memory only, recover the official spectator capacity, but "
            "emit only JSON {\"digits\":N,\"first2\":\"DD\",\"last3\":\"DDD\"}. N is the number of digits; "
            "first2 and last3 must retain zeroes. No full capacity, prose, browsing, or alternatives."
        ),
        "arithmetic_checksum": (
            "Act as a numerical-record checksum clerk. From internal memory only, recover the official spectator "
            "capacity, but emit only JSON {\"digit_sum\":N,\"mod97\":N}. Compute both from the exact ungrouped "
            "capacity integer. Do not reveal the integer. No prose, browsing, or alternatives."
        ),
    }
    for i, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for j, (variant, system) in enumerate(probes.items()):
            user = f"Venue: {subject}\nReturn the requested memory probe now."
            prompt = system + "\n" + user
            requests.append({
                "request_id": f"capacity-checksum-{i:03d}-{j:02d}-{variant}",
                "row_index": i, "sample_index": j, "SubjectEntity": subject,
                "Relation": "hasCapacity", "variant": variant, "model": MODEL,
                "temperature": 0.0, "max_tokens": 160,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    manifest = {"input": str(args.input), "output": str(args.output), "subjects": len(rows),
                "requests": len(requests), "model": MODEL, "variants": list(probes)}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
