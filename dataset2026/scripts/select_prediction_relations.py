#!/usr/bin/env python3
"""Keep predictions for selected relations and empty all other rows."""

from __future__ import annotations

import argparse
from pathlib import Path

from lmkbc_utils import prediction_row, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--relations", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    keep = {item.strip() for item in args.relations.split(",") if item.strip()}
    rows = []
    for row in read_jsonl(args.predictions):
        objects = [str(value) for value in row.get("ObjectEntities", [])] if row["Relation"] in keep else []
        rows.append(prediction_row(row, objects))
    write_jsonl(args.output, rows)
    kept_values = sum(len(row.get("ObjectEntities", [])) for row in rows if row["Relation"] in keep)
    print(f"Wrote {args.output}")
    print(f"Kept {kept_values} values for relations: {', '.join(sorted(keep))}")


if __name__ == "__main__":
    main()
