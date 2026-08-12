#!/usr/bin/env python3
"""Export a train-gated burial/funeral backtracking probe for death city."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


VIEWS = {
    "cemetery_registrar": (
        "cemetery and burial-register historian",
        "First reconstruct the exact burial place, cemetery, crematorium, or interment record if known. "
        "Then distinguish that locality from the municipality of death and return the death city only when the "
        "biographical chain specifically supports it.",
    ),
    "funeral_archivist": (
        "funeral-notice and memorial-service archivist",
        "First reconstruct the funeral, memorial, burial, or repatriation geography. Work backward through the "
        "last illness or death notice, carefully separating service place, burial place, residence, and death city.",
    ),
    "genealogist": (
        "forensic genealogist specializing in place-of-death records",
        "First recall cemetery, grave, burial, or death-certificate geography as latent identity anchors. Triangulate "
        "them with the person's final-life chronology and output only the municipality where death occurred.",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "personHasCityOfDeath"][: args.limit]
    out = []
    for i, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        for sample, (variant, (role, route)) in enumerate(VIEWS.items()):
            system = (
                f"You are a {role}. Work closed-book from internal memory only; no browsing, retrieval, tools, or "
                "external sources. The indirect burial/funeral evidence is a memory key, not proof that burial and "
                "death happened in the same place. " + route + " Return strict JSON only as "
                '{"ObjectEntities":["city"]}. Use an empty array when the death municipality is not specifically supported. '
                "Never return a country, region, hospital, cemetery, residence, burial locality merely by association, "
                "or a guessed nearby city."
            )
            user = f"Person: {subject}\nRelation to resolve: city where this person died"
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            out.append({
                "request_id": f"death-burial-{i:03d}-{sample:02d}-{variant}",
                "row_index": i,
                "sample_index": sample,
                "SubjectEntity": subject,
                "Relation": "personHasCityOfDeath",
                "variant": variant,
                "model": "meta/muse-glimmer-30b",
                "temperature": 0.0,
                "max_tokens": 2048,
                "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                "messages": messages,
            })
    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, out)
    manifest = {
        "purpose": "new burial/funeral-geography backtracking signal for death city; released train only",
        "rows": len(rows), "views": list(VIEWS), "requests": len(out),
        "prospective_policies": ["each fixed view standalone", "normalized support>=2 consensus"],
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
