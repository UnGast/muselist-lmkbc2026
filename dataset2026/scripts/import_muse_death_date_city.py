#!/usr/bin/env python3
"""Import strict date-conditioned death-city continuations."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

BAD = re.compile(r"unknown|uncertain|maybe|possibly| or |/|\[|\{|\||\n", re.I)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--subjects-from", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = {}
    for row in read_jsonl(args.responses):
        value = raw_content(row).strip().strip('"\'').strip()
        value = value[:-1].strip() if value.endswith(".") else value
        if value and len(value) <= 100 and not BAD.search(value) and not re.fullmatch(r"\d+", value):
            values[str(row["SubjectEntity"])] = [value]
    output = [
        {
            "SubjectEntity": row["SubjectEntity"],
            "Relation": "personHasCityOfDeath",
            "ObjectEntities": values.get(str(row["SubjectEntity"]), []),
        }
        for row in read_jsonl(args.subjects_from)
        if row.get("Relation") == "personHasCityOfDeath"
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print({"rows": len(output), "cities": sum(bool(r["ObjectEntities"]) for r in output)})


if __name__ == "__main__":
    main()
