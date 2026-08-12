#!/usr/bin/env python3
"""Import strict numeric area continuations from Wikipedia-slug calls."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--subjects-from", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = {}
    for row in read_jsonl(args.responses):
        raw = raw_content(row).strip()
        match = re.fullmatch(r"(?:\d{1,9})(?:\.\d{1,6})?", raw)
        values[str(row["SubjectEntity"])] = [match.group(0)] if match else []
    rows = [
        {
            "SubjectEntity": row["SubjectEntity"],
            "Relation": "hasArea",
            "ObjectEntities": values.get(str(row["SubjectEntity"]), []),
        }
        for row in read_jsonl(args.subjects_from)
        if row.get("Relation") == "hasArea"
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    print({"rows": len(rows), "values": sum(bool(r["ObjectEntities"]) for r in rows)})


if __name__ == "__main__":
    main()
