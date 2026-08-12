#!/usr/bin/env python3
"""Export prompts with reproducible, per-query released-train demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from demonstration_selection import select_demonstrations
from lmkbc_utils import ROOT, load_question_templates, read_jsonl, write_jsonl
from run_chat_experiment import make_messages


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_relation_modes(value: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in value.split(","):
        relation, separator, mode = item.strip().partition("=")
        if not separator or not relation or not mode:
            raise argparse.ArgumentTypeError("Use Relation=mode comma-separated syntax")
        result[relation] = mode
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--relation-modes", type=parse_relation_modes, required=True)
    parser.add_argument("--strategy", choices=["source", "relevant", "relevant_diverse"], required=True)
    parser.add_argument("--few-shot", type=int, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    train_by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(args.train):
        train_by_relation[str(row["Relation"])].append(row)
    templates = load_question_templates()

    requests = []
    selection_records = []
    relation_indices: dict[str, int] = defaultdict(int)
    for row in read_jsonl(args.input):
        relation = str(row["Relation"])
        if relation not in args.relation_modes:
            continue
        relation_indices[relation] += 1
        selected = select_demonstrations(row, train_by_relation.get(relation, []), args.few_shot, args.strategy)
        selected_rows = [item.row for item in selected]
        selected_metadata = [
            {
                "source_index": item.source_index,
                "SubjectEntity": item.row["SubjectEntity"],
                "relevance": round(item.relevance, 12),
            }
            for item in selected
        ]
        selection_records.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": relation,
                "demonstrations": selected_metadata,
            }
        )
        for sample_index in range(args.samples):
            mode = args.relation_modes[relation]
            request_id = (
                f"{args.strategy}-{mode}-{relation_indices[relation]:03d}-"
                f"{sample_index:02d}-{relation}-{row['SubjectEntity']}"
            )
            requests.append(
                {
                    "request_id": request_id,
                    "row_index": relation_indices[relation],
                    "sample_index": sample_index,
                    "SubjectEntity": row["SubjectEntity"],
                    "Relation": relation,
                    "mode": mode,
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "demonstration_selection": selected_metadata,
                    "messages": make_messages(
                        row,
                        mode,
                        sample_index,
                        templates,
                        {relation: selected_rows},
                        len(selected_rows),
                        True,
                    ),
                }
            )

    write_jsonl(args.output, requests)
    selection_path = args.output.with_suffix(".selections.jsonl")
    write_jsonl(selection_path, selection_records)
    manifest = {
        "input": str(args.input),
        "input_sha256": sha256(args.input),
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "selections": str(selection_path),
        "selections_sha256": sha256(selection_path),
        "model": args.model,
        "relation_modes": args.relation_modes,
        "strategy": args.strategy,
        "few_shot": args.few_shot,
        "samples": args.samples,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "request_count": len(requests),
        "selection_rule": "Exact target SubjectEntity/Relation keys are excluded before deterministic ranking.",
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
