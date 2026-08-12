#!/usr/bin/env python3
"""Export target-excluded train-vocabulary choices for person death city."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl


RELATION = "personHasCityOfDeath"
FRAMES = (
    "Recall the exact person's biography and choose only an explicit place-of-death fact.",
    "Mentally complete the exact person's encyclopedia death-place field before choosing.",
    "First decide whether this exact person is living; then distinguish death place from birthplace, residence, and career cities.",
    "Resolve namesakes and use obituary or structured P20 memory; do not choose from nationality or name shape alone.",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["SubjectEntity"]), str(row["Relation"])


def canonical_city(row: dict[str, Any]) -> str | None:
    values = canonical_objects(row)
    return values[0] if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    targets = [row for row in read_jsonl(args.input) if row["Relation"] == RELATION]
    train = [row for row in read_jsonl(args.train) if row["Relation"] == RELATION]
    baseline = {row_key(row): canonical_objects(row) for row in read_jsonl(args.baseline)}
    requests = []
    coverage = 0
    for index, target in enumerate(targets, start=1):
        key = row_key(target)
        pool = [row for row in train if row_key(row) != key]
        counts = Counter(
            normalize_string(city)
            for row in pool
            if (city := canonical_city(row))
        )
        display: dict[str, str] = {}
        for row in pool:
            city = canonical_city(row)
            if city:
                display.setdefault(normalize_string(city), city)
        candidates = [display[name] for name in sorted(counts, key=lambda name: (-counts[name], name))]
        gold_city = canonical_city(target)
        coverage += int(gold_city is not None and normalize_string(gold_city) in counts)
        direct = baseline.get(key, [])[:1]
        rendered = ", ".join(candidates)
        for frame_index, frame in enumerate(FRAMES):
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You make a closed-book KB decision using internal model memory only. "
                        "No browsing, retrieval, tools, or external facts. Candidate cities are "
                        "canonical values observed on other released training rows; their presence "
                        "does not imply that any candidate is correct for this person. Return JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"SubjectEntity: {target['SubjectEntity']}\nRelation: {RELATION}\n"
                        f"Untrusted direct candidate: {json.dumps(direct, ensure_ascii=False)}\n"
                        f"Allowed canonical city vocabulary: [{rendered}]\n"
                        f"Decision frame: {frame}\n"
                        "Return exactly {\"ObjectEntities\":[\"city\"]} with zero or one value. "
                        "The value must be copied from the vocabulary or from the untrusted direct "
                        "candidate. Return an empty list if the person is living, identity is "
                        "uncertain, or no explicit death-place fact is remembered."
                    ),
                },
            ]
            requests.append({
                "request_id": f"death-vocabulary-{index:03d}-{frame_index:02d}",
                "row_index": index,
                "sample_index": frame_index,
                "SubjectEntity": target["SubjectEntity"],
                "Relation": RELATION,
                "mode": "death_city_train_vocabulary_choice",
                "frame_index": frame_index,
                "candidate_cities": candidates,
                "untrusted_direct": direct,
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "messages": messages,
            })

    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Target-excluded released-train city-vocabulary decision gate.",
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "target_rows": len(targets),
        "requests": len(requests),
        "frames": list(FRAMES),
        "target_labels_rendered": False,
        "target_gold_city_covered_by_other_rows_audit_only": coverage,
        "model": args.model,
        "output": str(args.output),
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
