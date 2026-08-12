#!/usr/bin/env python3
"""Import strict municipality refinement JSON."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl


def parse(raw: str) -> str:
    try:
        value = json.loads(raw)
    except Exception:
        return ""
    city = value.get("municipality") if isinstance(value, dict) else None
    if not isinstance(city, str):
        return ""
    city = city.strip()
    if not city or len(city) > 100 or re.search(r"unknown|uncertain| or |/|\n", city, re.I):
        return ""
    return city


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--subjects-from", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = {
        str(row["SubjectEntity"]): ([city] if (city := parse(raw_content(row))) else [])
        for row in read_jsonl(args.responses)
    }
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
