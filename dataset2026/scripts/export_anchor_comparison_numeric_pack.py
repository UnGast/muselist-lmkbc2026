#!/usr/bin/env python3
"""Export leakage-safe same-model numeric comparisons to released-train anchors."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from lmkbc_utils import parse_float, read_jsonl, write_jsonl


RATIO_GRID = [
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.33,
    0.5,
    0.67,
    0.8,
    1.0,
    1.25,
    1.5,
    2.0,
    3.0,
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_value(row: dict[str, Any]) -> float | None:
    objects = row.get("ObjectEntities", [])
    if not objects:
        return None
    value = objects[0]
    if isinstance(value, list):
        value = value[0] if value else None
    return parse_float(value)


def quantile_anchors(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    ordered = sorted(
        (row for row in rows if numeric_value(row) and numeric_value(row) > 0),
        key=lambda row: (math.log(float(numeric_value(row))), row["SubjectEntity"]),
    )
    usable = []
    seen_values: set[float] = set()
    for row in ordered:
        value = float(numeric_value(row))
        if value in seen_values:
            continue
        seen_values.add(value)
        usable.append(row)
    if len(usable) < count:
        raise SystemExit(f"Only {len(usable)} usable anchors for requested count {count}")
    indices = [round(index * (len(usable) - 1) / (count - 1)) for index in range(count)]
    return [usable[index] for index in indices]


def messages(target: str, relation: str, anchor: str, anchor_value: float, mode: str) -> list[dict[str, str]]:
    measure = "land/surface area in square kilometres" if relation == "hasArea" else "normal spectator/event capacity"
    system = (
        "You compare memorized real-world quantities without browsing. The supplied reference value is a released "
        "calibration fact. Identify the exact target entity from its full name. Return only the requested JSON."
    )
    context = (
        f"Measure: {measure}.\nTarget: {target}\n"
        f"Reference: {anchor}\nReleased reference value: {anchor_value:g}\n"
    )
    if mode == "ordinal":
        task = (
            "Classify the target value relative to the reference. Use approximately_equal only when their ratio is "
            "between 0.8 and 1.25 inclusive. Otherwise use target_smaller or target_larger. "
            'Return exactly {"choice":"target_smaller"}, {"choice":"approximately_equal"}, or '
            '{"choice":"target_larger"}.'
        )
    elif mode == "ratio":
        options = ", ".join(f"{value:g}" for value in RATIO_GRID)
        task = (
            "Estimate target_value / reference_value. Choose the closest value from this fixed ratio grid: "
            f"[{options}]. Return exactly one JSON object such as " + '{"ratio":1.25}.'
        )
    else:
        raise ValueError(mode)
    return [{"role": "system", "content": system}, {"role": "user", "content": context + task}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--target-count", type=int, default=20)
    parser.add_argument("--anchor-count", type=int, default=5)
    parser.add_argument("--relations", nargs="+", default=["hasArea", "hasCapacity"])
    parser.add_argument("--modes", nargs="+", choices=["ordinal", "ratio"], default=["ordinal", "ratio"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    train = read_jsonl(args.train)
    requests = []
    manifest_anchors: dict[str, list[dict[str, Any]]] = {}
    for relation in args.relations:
        relation_rows = [row for row in train if row.get("Relation") == relation]
        targets = relation_rows[: args.target_count]
        target_keys = {(row["SubjectEntity"], row["Relation"]) for row in targets}
        anchor_pool = [row for row in relation_rows[args.target_count :] if (row["SubjectEntity"], row["Relation"]) not in target_keys]
        anchors = quantile_anchors(anchor_pool, args.anchor_count)
        manifest_anchors[relation] = [
            {"SubjectEntity": row["SubjectEntity"], "value": numeric_value(row)} for row in anchors
        ]
        for target_index, target in enumerate(targets, start=1):
            for anchor_index, anchor in enumerate(anchors, start=1):
                anchor_value = float(numeric_value(anchor))
                for mode in args.modes:
                    requests.append(
                        {
                            "request_id": f"{relation}-{target_index:03d}-{mode}-{anchor_index:02d}",
                            "SubjectEntity": target["SubjectEntity"],
                            "Relation": relation,
                            "mode": f"anchor_{mode}",
                            "anchor_index": anchor_index,
                            "anchor_subject": anchor["SubjectEntity"],
                            "anchor_value": anchor_value,
                            "ratio_grid": RATIO_GRID if mode == "ratio" else None,
                            "model": args.model,
                            "temperature": args.temperature,
                            "max_tokens": args.max_tokens,
                            "messages": messages(
                                str(target["SubjectEntity"]),
                                relation,
                                str(anchor["SubjectEntity"]),
                                anchor_value,
                                mode,
                            ),
                        }
                    )

    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Leakage-safe train-only anchor comparison gate for numeric relations.",
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "model": args.model,
        "target_policy": f"first {args.target_count} source-order rows per relation",
        "anchor_policy": f"{args.anchor_count} log-value quantiles over unique values from later rows only",
        "target_labels_in_prompts": False,
        "relations": args.relations,
        "modes": args.modes,
        "anchors": manifest_anchors,
        "ratio_grid": RATIO_GRID,
        "request_count": len(requests),
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
