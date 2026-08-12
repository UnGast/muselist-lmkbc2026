#!/usr/bin/env python3
"""Build a disjoint held-out train gate for the August 2026 dataset release."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import ROOT, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        type=Path,
        default=ROOT / "official_release_20260808" / "train.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "official_release_20260808" / "train_gate_after_five.jsonl",
    )
    parser.add_argument("--demonstrations", type=int, default=5)
    parser.add_argument(
        "--gate-offset",
        type=int,
        help="Optional source-order start index for the gate, independent of the demonstration count.",
    )
    parser.add_argument("--rows-per-relation", type=int, default=10)
    args = parser.parse_args()

    by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(args.train):
        by_relation[row["Relation"]].append(row)

    gate = []
    relation_counts = {}
    for relation in sorted(by_relation):
        pool = by_relation[relation]
        start = args.gate_offset if args.gate_offset is not None else args.demonstrations
        stop = min(len(pool), start + args.rows_per_relation)
        selected = pool[start:stop]
        gate.extend(selected)
        relation_counts[relation] = {
            "available": len(pool),
            "demonstration_indices": [0, min(args.demonstrations, len(pool)) - 1],
            "gate_indices": [start, stop - 1] if selected else [],
            "gate_rows": len(selected),
        }

    write_jsonl(args.output, gate)
    manifest = {
        "source": str(args.train),
        "source_sha256": sha256(args.train),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "selection": (
            f"Within each relation in source order, reserve the first {args.demonstrations} rows "
            f"as prompt demonstrations and score up to {args.rows_per_relation} rows starting at "
            f"index {args.gate_offset if args.gate_offset is not None else args.demonstrations}."
        ),
        "demonstrations": args.demonstrations,
        "gate_offset": args.gate_offset,
        "rows_per_relation": args.rows_per_relation,
        "rows": len(gate),
        "relations": relation_counts,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
