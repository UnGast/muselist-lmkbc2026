#!/usr/bin/env python3
"""Apply a train-frozen Wikipedia award-list geometry replacement policy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--wikipedia", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-count-ratio", type=float, default=0.75)
    parser.add_argument("--max-count-ratio", type=float, default=0.90)
    parser.add_argument("--min-list-overlap", type=float, default=0.80)
    args = parser.parse_args()

    base_rows = [r for r in read_jsonl(args.base) if r.get("Relation") == "awardWonBy"]
    wikipedia = {
        str(r["SubjectEntity"]): [str(v) for v in canonical_objects(r)]
        for r in read_jsonl(args.wikipedia)
        if r.get("Relation") == "awardWonBy"
    }
    output = []
    audit = []
    for row in base_rows:
        subject = str(row["SubjectEntity"])
        base = [str(v) for v in canonical_objects(row)]
        alternate = wikipedia.get(subject, [])
        base_set, alternate_set = set(base), set(alternate)
        count_ratio = len(alternate_set) / max(1, len(base_set))
        list_overlap = len(base_set & alternate_set) / max(1, len(alternate_set))
        qualifies = bool(alternate_set) and (
            args.min_count_ratio <= count_ratio < args.max_count_ratio
            and list_overlap >= args.min_list_overlap
        )
        chosen = alternate if qualifies else base
        output.append({
            "SubjectEntity": subject,
            "Relation": "awardWonBy",
            "ObjectEntities": chosen,
        })
        audit.append({
            "SubjectEntity": subject,
            "base_count": len(base_set),
            "wikipedia_count": len(alternate_set),
            "count_ratio": count_ratio,
            "list_overlap": list_overlap,
            "replaced": qualifies,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    report = {
        "policy": {
            "min_count_ratio_inclusive": args.min_count_ratio,
            "max_count_ratio_exclusive": args.max_count_ratio,
            "min_list_overlap_inclusive": args.min_list_overlap,
        },
        "base": str(args.base),
        "base_sha256": sha256(args.base),
        "wikipedia": str(args.wikipedia),
        "wikipedia_sha256": sha256(args.wikipedia),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "replaced_rows": sum(r["replaced"] for r in audit),
        "audit": audit,
    }
    args.output.with_suffix(".policy_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
