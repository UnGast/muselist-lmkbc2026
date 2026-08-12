#!/usr/bin/env python3
"""Parse conservative title fields from categorymembers continuations."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

TITLE = re.compile(r'"title"\s*:\s*"([^"\\]{2,160})"')
BAD = re.compile(r"award|prize|medal|category:|template:|list of|recipients|laureates|winners", re.I)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--subjects-from", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values: dict[str, list[str]] = {}
    for row in read_jsonl(args.responses):
        seen = set()
        names = []
        for match in TITLE.finditer(raw_content(row)):
            name = match.group(1).replace("\\u0026", "&").strip()
            key = name.casefold()
            if BAD.search(name) or key in seen:
                continue
            seen.add(key)
            names.append(name)
        values[str(row["SubjectEntity"])] = names
    rows = [
        {"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy", "ObjectEntities": values.get(str(row["SubjectEntity"]), [])}
        for row in read_jsonl(args.subjects_from)
        if row.get("Relation") == "awardWonBy"
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    print(json.dumps({"rows": len(rows), "recipients": sum(len(row["ObjectEntities"]) for row in rows)}, indent=2))


if __name__ == "__main__":
    main()
