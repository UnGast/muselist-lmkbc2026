#!/usr/bin/env python3
"""Export two independent specialist views for within-row award identity deduplication."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl


VIEWS = {
    "authority_control": (
        "Act as a senior bibliographic authority-control librarian. Resolve only whether entries in one indexed name "
        "list are variant access points for the identical person/entity. Use knowledge of full names, initials, "
        "titles, married names, transliterations, diacritics, and established aliases. Do not use award membership, "
        "fame, occupation, nationality, or plausibility. Never merge relatives, namesakes, collaborators, or people "
        "sharing surnames."
    ),
    "knowledge_graph": (
        "Act as an expert knowledge-graph entity-resolution curator reconciling labels to stable real-world entity IDs. "
        "Group indexed labels only when they certainly map to the same entity ID despite expanded middle names, "
        "initials, titles, spelling systems, diacritics, or common aliases. Ignore award correctness and all list "
        "membership implications. Never merge merely similar or related entities."
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()
    requests = []
    for row_index, row in enumerate(read_jsonl(args.predictions), 1):
        if row.get("Relation") != "awardWonBy":
            continue
        values = canonical_objects(row)
        for view_index, (view, identity) in enumerate(VIEWS.items(), 1):
            system = (
                identity + " Return valid JSON only as "
                '{"duplicate_index_groups":[[0,4]]}. Each group must contain zero-based indices denoting one '
                "identical entity. Omit singletons and return an empty list when no duplicate identity is certain."
            )
            user = f"Indexed reference names:\n{json.dumps(list(enumerate(values)), ensure_ascii=False)}"
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            requests.append({
                "request_id": f"award-within-row-extension-{row_index:03d}-{view}",
                "SubjectEntity": row["SubjectEntity"],
                "Relation": "awardWonBy",
                "reference_names": values,
                "variant": view,
                "sample_index": view_index,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 4096,
                "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                "messages": messages,
            })
    args.output.parent.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Two specialist extensions to the frozen generic within-row identity audit",
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "views": list(VIEWS),
        "requests": len(requests),
        "prospective_policy": "delete later alias only when an index pair is supported by at least 2 of 3 identity views",
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
