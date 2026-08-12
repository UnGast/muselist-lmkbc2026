#!/usr/bin/env python3
"""Import strict integer continuations from the venue record-key route."""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--subjects-from", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    values: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for row in read_jsonl(args.responses):
        raw = raw_content(row).strip()
        match = re.fullmatch(r"(\d{2,7})", raw)
        values[str(row["variant"])][str(row["SubjectEntity"])] = [match.group(1)] if match else []
    subjects = [r for r in read_jsonl(args.subjects_from) if r.get("Relation") == "hasCapacity"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for variant in sorted(values):
        rows = [{"SubjectEntity": r["SubjectEntity"], "Relation": "hasCapacity",
                 "ObjectEntities": values[variant].get(str(r["SubjectEntity"]), [])} for r in subjects]
        write_jsonl(args.output_dir / f"{variant}.predictions.jsonl", rows)


if __name__ == "__main__":
    main()
