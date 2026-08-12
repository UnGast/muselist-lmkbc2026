#!/usr/bin/env python3
"""Replace award predictions only for resolved dedicated List_of_* pages."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_slug(raw: str) -> str:
    try:
        value = str(json.loads(raw).get("list_article_slug") or "").strip()
    except Exception:
        return ""
    return value if re.fullmatch(r"[A-Za-z0-9_()%.,'\-]+", value) else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--wikipedia", type=Path, required=True)
    parser.add_argument("--identity-responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-wikipedia-count", type=int, default=50)
    args = parser.parse_args()

    slugs = {
        str(row["SubjectEntity"]): parse_slug(raw_content(row))
        for row in read_jsonl(args.identity_responses)
    }
    wikipedia = {
        str(row["SubjectEntity"]): [str(v) for v in canonical_objects(row)]
        for row in read_jsonl(args.wikipedia)
        if row.get("Relation") == "awardWonBy"
    }
    output = []
    audit = []
    for row in read_jsonl(args.base):
        if row.get("Relation") != "awardWonBy":
            continue
        subject = str(row["SubjectEntity"])
        base = [str(v) for v in canonical_objects(row)]
        alternate = wikipedia.get(subject, [])
        slug = slugs.get(subject, "")
        qualifies = (
            slug.startswith("List_of_")
            and len(set(alternate)) >= args.min_wikipedia_count
        )
        output.append({
            "SubjectEntity": subject,
            "Relation": "awardWonBy",
            "ObjectEntities": alternate if qualifies else base,
        })
        audit.append({
            "SubjectEntity": subject,
            "list_article_slug": slug or None,
            "base_count": len(base),
            "wikipedia_count": len(alternate),
            "replaced": qualifies,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    report = {
        "policy": {
            "mode": "replace_only_substantial_dedicated_list_article",
            "slug_prefix": "List_of_",
            "min_unique_wikipedia_count": args.min_wikipedia_count,
        },
        "base": str(args.base),
        "base_sha256": sha256(args.base),
        "wikipedia": str(args.wikipedia),
        "wikipedia_sha256": sha256(args.wikipedia),
        "identity_responses": str(args.identity_responses),
        "identity_responses_sha256": sha256(args.identity_responses),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "replaced_rows": sum(row["replaced"] for row in audit),
        "audit": audit,
    }
    args.output.with_suffix(".policy_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
