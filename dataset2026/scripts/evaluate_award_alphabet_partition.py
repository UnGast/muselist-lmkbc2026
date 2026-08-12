#!/usr/bin/env python3
"""Parse alphabet-partitioned rosters and compare their union with a base."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl


def parse(raw: str) -> list[str]:
    out, seen = [], set()
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        line = re.sub(r"\s*[—–-]\s*\d{4}.*$", "", line).strip()
        line = line.strip('"\'`[]')
        if not line or len(line) > 120 or line.startswith(("Here ", "I ", "Note", "Award:")):
            continue
        key = normalize_string(line)
        if key and key not in seen:
            seen.add(key); out.append(line)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    by_key, meta = defaultdict(list), {}
    for row in read_jsonl(args.responses):
        if row.get("synthetic_terminal_empty"):
            key = (int(row["row_index"]), str(row["SubjectEntity"]))
            meta[key] = str(row["SubjectEntity"])
            continue
        key = (int(row["row_index"]), str(row["SubjectEntity"]))
        by_key[key].extend(parse(raw_content(row)))
        meta[key] = str(row["SubjectEntity"])
    partition_rows = []
    for key in sorted(meta):
        display = {}
        for value in by_key[key]: display.setdefault(normalize_string(value), value)
        partition_rows.append({"SubjectEntity": meta[key], "Relation": "awardWonBy",
                               "ObjectEntities": list(display.values())})
    base_map = {(r["SubjectEntity"], r["Relation"]): r for r in read_jsonl(args.base)}
    union_rows = []
    for row in partition_rows:
        old = base_map[(row["SubjectEntity"], "awardWonBy")]
        display = {}
        for value in [*old.get("ObjectEntities", []), *row["ObjectEntities"]]:
            display.setdefault(normalize_string(str(value)), str(value))
        union_rows.append({"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy",
                           "ObjectEntities": list(display.values())})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    part_path, union_path = args.output_dir / "partitions.predictions.jsonl", args.output_dir / "union.predictions.jsonl"
    write_jsonl(part_path, partition_rows); write_jsonl(union_path, union_rows)
    report = {"partition": evaluate_matching_predictions(partition_rows, read_jsonl(args.gold))["awardWonBy"],
              "base": evaluate_matching_predictions([base_map[(r["SubjectEntity"], "awardWonBy")] for r in partition_rows], read_jsonl(args.gold))["awardWonBy"],
              "union": evaluate_matching_predictions(union_rows, read_jsonl(args.gold))["awardWonBy"],
              "partition_predictions": str(part_path), "union_predictions": str(union_path)}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
