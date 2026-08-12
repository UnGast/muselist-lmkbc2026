#!/usr/bin/env python3
"""Export a fixed Qwen 3.5 27B train scout for the three weak relations."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, load_question_templates, read_jsonl, write_jsonl
from run_chat_experiment import make_messages


VARIANTS = {
    "hasArea": [
        "area_single",
        "area_type_calibrated",
        "area_precision_recall",
        "area_alias_memory",
        "area_infobox_field",
        "area_distinctive_memory",
    ],
    "hasCapacity": [
        "capacity_context",
        "capacity_single",
        "capacity_official",
        "capacity_type_calibrated",
        "capacity_precision_recall",
        "capacity_exact_memory",
        "capacity_alias_memory",
        "capacity_infobox_strict",
        "capacity_published_seating",
        "capacity_nonround_memory",
        "capacity_confidence_memory",
        "capacity_recognized_venue",
        "capacity_wikidata_field",
        "capacity_exact_abstain_zeroshot",
    ],
    "personHasCityOfDeath": [
        "deathcity_strict",
        "deathcity_recall",
        "deathcity_biography",
        "deathcity_place_recall",
        "deathcity_precision_recall",
        "deathcity_obituary_anchor",
        "deathcity_registry",
        "deathcity_died_in_phrase",
        "deathcity_infobox_field",
        "deathcity_place_memory_abstain",
        "deathcity_final_location_recall",
    ],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "official_release_20260808" / "train_gate_after_five.jsonl",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "official_release_20260808" / "train.jsonl",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="qwen/qwen3.5-27b")
    parser.add_argument("--few-shot", type=int, default=5)
    args = parser.parse_args()

    train_by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(args.train):
        train_by_relation[row["Relation"]].append(row)
    templates = load_question_templates()

    requests = []
    relation_indices = defaultdict(int)
    for row in read_jsonl(args.input):
        relation = row["Relation"]
        if relation not in VARIANTS:
            continue
        relation_indices[relation] += 1
        for variant in VARIANTS[relation]:
            request_id = (
                f"{relation_indices[relation]:03d}-{relation}-{variant}-{row['SubjectEntity']}"
            )
            requests.append(
                {
                    "request_id": request_id,
                    "row_index": relation_indices[relation],
                    "sample_index": 0,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "mode": variant,
                    "variant": variant,
                    "model": args.model,
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "messages": make_messages(
                        row,
                        variant,
                        0,
                        templates,
                        train_by_relation,
                        args.few_shot,
                        True,
                    ),
                }
            )

    write_jsonl(args.output, requests)
    manifest = {
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "model": args.model,
        "few_shot": args.few_shot,
        "temperature": 0.0,
        "max_tokens": 256,
        "variants": VARIANTS,
        "request_count": len(requests),
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
