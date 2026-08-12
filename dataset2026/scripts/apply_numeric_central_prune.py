#!/usr/bin/env python3
"""Apply a fixed central-value numeric pruning policy."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import zipfile
from pathlib import Path
from typing import Any

from lmkbc_utils import parse_float, read_jsonl, write_jsonl


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.8g}"


def parse_relations(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def numeric_values(objects: list[Any]) -> list[float]:
    values = []
    for obj in objects:
        parsed = parse_float(str(obj))
        if parsed is not None:
            values.append(parsed)
    return values


def central_values(values: list[float], policy: str, tolerance: float) -> list[str]:
    if len(values) <= 1:
        return [fmt(value) for value in values]
    center = statistics.median(values)
    if policy == "median":
        return [fmt(center)]
    if policy == "closest":
        best = min(values, key=lambda value: (abs(value - center), values.index(value)))
        return [fmt(best)]
    if policy == "band":
        kept = [value for value in values if center and abs(value - center) / abs(center) <= tolerance]
        if not kept:
            kept = [min(values, key=lambda value: abs(value - center))]
        out = []
        seen = set()
        for value in kept:
            text = fmt(value)
            if text not in seen:
                seen.add(text)
                out.append(text)
        return out
    raise ValueError(policy)


def write_zip(jsonl_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, arcname="submission.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--changes", type=Path, required=True)
    parser.add_argument("--relations", default="hasArea")
    parser.add_argument("--policy", choices=["median", "closest", "band"], default="band")
    parser.add_argument("--tolerance", type=float, default=0.33)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    relations = parse_relations(args.relations)
    changes: list[dict[str, str]] = []
    for row in rows:
        if row["Relation"] not in relations:
            continue
        old = [str(obj) for obj in row.get("ObjectEntities", [])]
        values = numeric_values(old)
        if len(values) <= 1:
            continue
        new = central_values(values, args.policy, args.tolerance)
        if new == old:
            continue
        row["ObjectEntities"] = new
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "old": "|".join(old),
                "new": "|".join(new),
                "dropped": "|".join(value for value in old if value not in new),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rows)
    args.changes.parent.mkdir(parents=True, exist_ok=True)
    with args.changes.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "Relation", "old", "new", "dropped"], delimiter="\t")
        writer.writeheader()
        writer.writerows(changes)
    if args.zip:
        write_zip(args.output, args.zip)

    report = {
        "input": str(args.input),
        "output": str(args.output),
        "relations": sorted(relations),
        "policy": args.policy,
        "tolerance": args.tolerance,
        "changed_rows": len(changes),
        "dropped_values": sum(len(change["dropped"].split("|")) for change in changes if change["dropped"]),
        "sample_changes": changes[:10],
        "sha256": {
            "input": sha256(args.input),
            "output": sha256(args.output),
            "changes": sha256(args.changes),
            **({"zip": sha256(args.zip)} if args.zip else {}),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
