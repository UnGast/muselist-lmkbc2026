#!/usr/bin/env python3
"""Import conservative death-city lexical branch outputs."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def parse(raw: str, branch: str) -> str:
    try:
        value = str(json.loads(raw).get("city") or "").strip()
    except Exception:
        return ""
    if not value or len(value) > 100 or re.search(r"unknown|maybe|possibly| or |/", value, re.I):
        return ""
    first = next((c.upper() for c in value if c.isalpha()), "")
    lo, hi = branch.split("-")
    return value if lo <= first <= hi else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--subjects-from", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values: dict[str, list[str]] = defaultdict(list)
    for row in read_jsonl(args.responses):
        value = parse(raw_content(row), str(row["variant"]))
        if value and value.casefold() not in {v.casefold() for v in values[str(row["SubjectEntity"])]}:
            values[str(row["SubjectEntity"])].append(value)
    subjects = [r for r in read_jsonl(args.subjects_from) if r.get("Relation") == "personHasCityOfDeath"]
    output = [{"SubjectEntity": r["SubjectEntity"], "Relation": "personHasCityOfDeath",
               "ObjectEntities": values.get(str(r["SubjectEntity"]), [])} for r in subjects]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    print(json.dumps({"rows": len(output), "cities": sum(len(r["ObjectEntities"]) for r in output)}, indent=2))


if __name__ == "__main__":
    main()
