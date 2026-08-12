#!/usr/bin/env python3
"""Export LM-KBC prompt requests as JSONL for local or remote batch inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, load_question_templates, read_jsonl, write_jsonl
from run_chat_experiment import make_messages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=["direct", "definition", "nullable_abstain", "description", "numeric_conservative", "consensus", "award_concise", "award_canonical", "award_decompose", "award_precision", "award_recall", "award_long_precise", "award_anti_famous", "award_institutional", "award_ultra_precision", "deathcity_strict", "deathcity_recall", "deathcity_biography", "deathcity_place_recall", "deathcity_precision_recall", "deathcity_crosscheck", "deathcity_obituary_anchor", "deathcity_registry", "deathcity_died_in_phrase", "deathcity_infobox_field", "deathcity_place_memory_abstain", "deathcity_final_location_recall", "capacity_context", "capacity_single", "capacity_variants", "capacity_official", "capacity_type_calibrated", "capacity_precision_recall", "capacity_exact_memory", "capacity_alias_memory", "capacity_infobox_strict", "capacity_published_seating", "capacity_nonround_memory", "capacity_confidence_memory", "capacity_recognized_venue", "capacity_wikidata_field", "capacity_exact_abstain_zeroshot", "area_single", "area_type_calibrated", "area_precision_recall", "area_alias_memory", "area_infobox_field", "area_distinctive_memory"], default="definition")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--few-shot", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--relations", default="")
    parser.add_argument("--relaxed-json", action="store_true")
    parser.add_argument("--model", default="")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    if args.relations:
        allowed = {item.strip() for item in args.relations.split(",") if item.strip()}
        rows = [row for row in rows if row["Relation"] in allowed]
    if args.offset:
        rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    train_by_relation: dict[str, list[dict[str, Any]]] = {}
    if args.train.exists():
        for row in read_jsonl(args.train):
            train_by_relation.setdefault(row["Relation"], []).append(row)
    templates = load_question_templates()

    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{args.mode}"
    output = args.output or ROOT / "runs" / "prompt_packs" / f"{run_id}.jsonl"
    requests = []
    for row_index, row in enumerate(rows, start=1):
        for sample_index in range(args.samples):
            request_id = f"{row_index:05d}-{sample_index:03d}-{row['Relation']}-{row['SubjectEntity']}"
            requests.append({
                "request_id": request_id,
                "row_index": row_index,
                "sample_index": sample_index,
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "mode": args.mode,
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": make_messages(
                    row,
                    args.mode,
                    sample_index,
                    templates,
                    train_by_relation,
                    args.few_shot,
                    not args.relaxed_json,
                ),
            })

    write_jsonl(output, requests)
    manifest = {
        "input": str(args.input),
        "train": str(args.train),
        "mode": args.mode,
        "samples": args.samples,
        "few_shot": args.few_shot,
        "relations": args.relations,
        "limit": args.limit,
        "offset": args.offset,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "output": str(output),
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(requests)} requests to {output}")


if __name__ == "__main__":
    main()
