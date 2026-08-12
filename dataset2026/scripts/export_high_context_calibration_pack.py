#!/usr/bin/env python3
"""Export high-context ICL packs with target-external released-train examples."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, normalize_string, parse_float, read_jsonl, write_jsonl


RELATIONS = ("hasArea", "hasCapacity", "personHasCityOfDeath")
MODES = ("full", "nearest40", "diverse40")


def similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, normalize_string(left), normalize_string(right)).ratio()


def answer_signature(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(normalize_string(value) for value in canonical_objects(row))


def diverse_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    numeric = all(row["Relation"] in {"hasArea", "hasCapacity"} for row in rows)
    if numeric:
        sortable = []
        for index, row in enumerate(rows):
            values = [value for raw in canonical_objects(row) if (value := parse_float(raw)) is not None]
            sortable.append((values[0] if values else float("inf"), index, row))
        ordered = [row for _, _, row in sorted(sortable)]
        if len(ordered) <= limit:
            return ordered
        indices = [round(position * (len(ordered) - 1) / (limit - 1)) for position in range(limit)]
        return [ordered[index] for index in indices]

    selected = []
    seen = set()
    for row in rows:
        signature = answer_signature(row)
        if signature and signature not in seen:
            selected.append(row)
            seen.add(signature)
        if len(selected) == limit:
            return selected
    for row in rows:
        if row not in selected:
            selected.append(row)
        if len(selected) == limit:
            break
    return selected


def select_examples(target: dict[str, Any], candidates: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "full":
        return candidates
    if mode == "nearest40":
        return sorted(
            candidates,
            key=lambda row: (-similarity(target["SubjectEntity"], row["SubjectEntity"]), row["SubjectEntity"]),
        )[:40]
    return diverse_rows(candidates, 40)


def relation_instruction(relation: str) -> str:
    if relation == "hasArea":
        return "Return the benchmark-style total area in square kilometres as one bare numeric string."
    if relation == "hasCapacity":
        return "Return the benchmark-style normal spectator/event capacity as one bare numeric string."
    return "Return one canonical city of death, or an empty list if the person is living or the city is not remembered."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--targets-input", type=Path)
    parser.add_argument("--demonstrations-input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relations", default=",".join(RELATIONS))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--demo-offset", type=int, default=20)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    args = parser.parse_args()

    relations = [value.strip() for value in args.relations.split(",") if value.strip()]
    modes = [value.strip() for value in args.modes.split(",") if value.strip()]
    if any(value not in RELATIONS for value in relations) or any(value not in MODES for value in modes):
        raise SystemExit("Unsupported relation or mode")

    targets_input = args.targets_input or args.input
    demonstrations_input = args.demonstrations_input or args.input
    target_rows_all = read_jsonl(targets_input)
    demonstration_rows_all = read_jsonl(demonstrations_input)
    requests = []
    selections = []
    for relation in relations:
        relation_rows = [row for row in target_rows_all if row["Relation"] == relation]
        targets = relation_rows[args.offset : args.offset + args.limit]
        demonstration_pool = [
            row for row in demonstration_rows_all if row["Relation"] == relation
        ][args.demo_offset :]
        for target_index, target in enumerate(targets, start=args.offset + 1):
            target_key = (target["SubjectEntity"], relation)
            candidates = [
                row for row in demonstration_pool
                if (row["SubjectEntity"], row["Relation"]) != target_key
            ]
            for mode_index, mode in enumerate(modes, start=1):
                examples = select_examples(target, candidates, mode)
                rendered = [
                    {
                        "SubjectEntity": row["SubjectEntity"],
                        "Relation": relation,
                        "ObjectEntities": canonical_objects(row),
                    }
                    for row in examples
                ]
                user = (
                    "The following released training examples define the relation's answer convention and empirical "
                    "range. They are calibration examples, not facts about the target.\n"
                    + "\n".join(json.dumps(row, ensure_ascii=False) for row in rendered)
                    + f"\n\nTarget SubjectEntity: {target['SubjectEntity']}\nRelation: {relation}\n"
                    + relation_instruction(relation)
                    + '\nReturn valid JSON only as {"ObjectEntities":["answer"]}.'
                )
                request_id = f"{relation}-{target_index:03d}-{mode_index:02d}-{mode}"
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You answer a closed-book knowledge-base completion task using internal model knowledge "
                            "and released calibration examples. Do not browse, retrieve, call tools, or infer the "
                            "target answer by copying an unrelated example. Output only the requested JSON."
                        ),
                    },
                    {"role": "user", "content": user},
                ]
                prompt_sha = hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                requests.append(
                    {
                        "request_id": request_id,
                        "SubjectEntity": target["SubjectEntity"],
                        "Relation": relation,
                        "mode": "high_context_calibration",
                        "calibration_mode": mode,
                        "demonstration_count": len(examples),
                        "demonstration_subjects": [row["SubjectEntity"] for row in examples],
                        "prompt_sha256": prompt_sha,
                        "model": args.model,
                        "temperature": 0.0,
                        "max_tokens": 128,
                        "messages": messages,
                    }
                )
                selections.append(
                    {
                        "request_id": request_id,
                        "target": target["SubjectEntity"],
                        "relation": relation,
                        "mode": mode,
                        "examples": rendered,
                        "prompt_sha256": prompt_sha,
                    }
                )

    write_jsonl(args.output, requests)
    selections_path = args.output.with_suffix(".selections.jsonl")
    write_jsonl(selections_path, selections)
    manifest = {
        "purpose": "Train-only high-context ICL gate; target rows are excluded from demonstrations.",
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "targets_input": str(targets_input),
        "targets_input_sha256": hashlib.sha256(targets_input.read_bytes()).hexdigest(),
        "demonstrations_input": str(demonstrations_input),
        "demonstrations_input_sha256": hashlib.sha256(demonstrations_input.read_bytes()).hexdigest(),
        "relations": relations,
        "modes": modes,
        "offset": args.offset,
        "limit": args.limit,
        "demo_offset": args.demo_offset,
        "request_count": len(requests),
        "target_count": len({(row["SubjectEntity"], row["Relation"]) for row in requests}),
        "output": str(args.output),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "selections": str(selections_path),
        "selections_sha256": hashlib.sha256(selections_path.read_bytes()).hexdigest(),
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
