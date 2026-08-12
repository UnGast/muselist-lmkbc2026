#!/usr/bin/env python3
"""Export semantic-role-partitioned assistant-side award residual ledgers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


ROLES = {
    "creative": "writers, artists, filmmakers, performers, designers, or other creative practitioners",
    "scientific": "scientists, engineers, scholars, physicians, researchers, or inventors",
    "civic": "public servants, activists, diplomats, humanitarians, religious figures, or community leaders",
    "athletic": "athletes, coaches, teams, sporting bodies, or other sports recipients",
    "organizational": "companies, institutions, associations, publications, projects, collectives, or non-human recipient entities",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()
    base = {(r["SubjectEntity"], r["Relation"]): [str(v) for v in r.get("ObjectEntities", [])]
            for r in read_jsonl(args.base)}
    rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "awardWonBy"]
    rows = rows[:args.limit] if args.limit else rows
    output = []
    for row_index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        known = base.get((subject, "awardWonBy"), [])
        for sample_index, (role, description) in enumerate(ROLES.items()):
            prefix = (f"== {subject}: Known candidate recipients ==\n"
                      + "".join(f"* {value}\n" for value in known)
                      + f"== Missing {role} recipients ==\n* ")
            system = (
                "Continue the assistant's unfinished exact-award archive from internal memory only. "
                "No browsing, tools, search, explanation, nominees, presenters, jurors, related awards, or placeholders. "
                f"Search only for omitted direct recipients in this semantic slice: {description}. "
                "The known-candidate section is exclusion context: do not repeat any of its entries. "
                "Emit only additional direct recipients as bullets and stop when none is strongly remembered."
            )
            user = f"Exact award: {subject}\nSemantic recipient slice: {role}\nContinue only the final empty bullet."
            output.append({
                "request_id": f"award-role-residual-{row_index:03d}-{sample_index:02d}-{role}",
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": subject,
                "Relation": "awardWonBy",
                "variant": f"wikitext_residual_{role}",
                "role_partition": role,
                "existing_count": len(known),
                "assistant_prefill": prefix,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 4096,
                "prompt_sha256": hashlib.sha256((system + "\n" + user + "\n" + prefix).encode()).hexdigest(),
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": prefix},
                ],
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    manifest = {
        "purpose": "Train-gated semantic-role-partitioned assistant award residual",
        "input": str(args.input), "base": str(args.base), "output": str(args.output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "subjects": len(rows), "requests": len(output), "roles": list(ROLES), "model": args.model,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
