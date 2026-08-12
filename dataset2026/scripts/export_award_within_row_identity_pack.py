#!/usr/bin/env python3
"""Export one full-list duplicate-identity audit per award row."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()
    requests = []
    for index, row in enumerate(read_jsonl(args.predictions), 1):
        if row.get("Relation") != "awardWonBy":
            continue
        values = canonical_objects(row)
        system = (
            "Audit a list of names for duplicate aliases of the exact same real person or entity. This is pure "
            "identity resolution. Do not use or infer award membership, correctness, fame, occupation, nationality, "
            "or plausibility. Account for initials, omitted middle names, birth/married names, transliteration, "
            "diacritics, titles, regnal names, and common aliases. Never merge distinct people who share a surname, "
            "given name, family relationship, office, or organization. Return valid JSON only as "
            '{"duplicate_index_groups":[[0,4]]}. Each group must contain zero-based indices that specifically denote '
            "one identical entity. Omit singletons; use an empty list when no duplicates are certain."
        )
        user = f"Indexed reference names:\n{json.dumps(list(enumerate(values)), ensure_ascii=False)}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        requests.append({
            "request_id": f"award-within-row-identity-{index:03d}",
            "SubjectEntity": row["SubjectEntity"],
            "Relation": "awardWonBy",
            "reference_names": values,
            "model": args.model,
            "temperature": 0.0,
            "max_tokens": 4096,
            "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
            "messages": messages,
        })
    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Released-train full-row duplicate identity audit",
        "predictions": str(args.predictions),
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "requests": len(requests),
        "policy_frozen_before_inference": (
            "For every valid returned group, retain the lowest-index name and delete later indices; "
            "adopt only if released-train award F1 improves and no individual award-row F1 decreases"
        ),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
