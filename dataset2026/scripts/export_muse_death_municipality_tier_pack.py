#!/usr/bin/env python3
"""Export mutually exclusive municipality-prominence death-place memory shards."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


TIERS = {
    "capital_global": (
        "a national or territorial capital, or a globally prominent primary metropolis"
    ),
    "regional_city": (
        "a non-capital regional city, major provincial centre, satellite city, or ordinary large city"
    ),
    "small_locality": (
        "a small city, town, village, municipality, resort, rural locality, or other low-prominence place"
    ),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--model", default="meta/muse-glimmer-30b")
    a = p.parse_args()
    rows = [r for r in read_jsonl(a.input) if r.get("Relation") == "personHasCityOfDeath"]
    rows = rows[: a.limit] if a.limit else rows
    requests = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample_index, (tier, scope) in enumerate(TIERS.items()):
            system = (
                "You are a closed-book biographical authority-file archivist assigned one mutually exclusive "
                "municipality-prominence drawer. Recover the municipality where the exact person died only if "
                "that municipality belongs in the assigned drawer. Use internal pretrained memory only; no "
                "browsing, retrieval, tools, or outside facts. Distinguish death place from birthplace, residence, "
                "workplace, burial place, funeral site, obituary dateline, hospital namesake, district, region, and "
                "country. Do not move a remembered place into a more famous nearby city. Return strict JSON only: "
                '{"ObjectEntities":["canonical English municipality"]}. Return an empty list when the death city '
                "is not specifically remembered or belongs to either other drawer."
            )
            user = (
                f"Exact person: {subject}\n"
                f"Assigned municipality drawer: {scope}\n"
                "Recover the one exact death municipality only if it belongs here."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            requests.append({
                "request_id": f"death-tier-{row_index:03d}-{sample_index}-{tier}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "personHasCityOfDeath",
                "variant": tier,
                "model": a.model,
                "temperature": 0.0,
                "max_tokens": 1536,
                "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                "messages": messages,
            })
    a.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(a.output, requests)
    manifest = {
        "purpose": "released-train-only death municipality prominence partition",
        "subjects": len(rows),
        "tiers": TIERS,
        "requests": len(requests),
        "prospective_policies": [
            "three-tier union standalone",
            "replace current when tier union nonempty",
            "fallback on current empty",
            "union with current",
        ],
        "output_sha256": hashlib.sha256(a.output.read_bytes()).hexdigest(),
    }
    a.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
