#!/usr/bin/env python3
"""Sweep within-row numeric ratio-child pruning policies.

The intended use is diagnostic: current numeric predictions often contain
generated factor chains such as A, 4/3*A, 2*A, or 3*A. This script removes one
side of near-ratio pairs and scores the result with the official local scorer.
It uses no external facts and does not inspect hidden labels.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_predictions, parse_float, read_jsonl, write_jsonl


DEFAULT_RATIOS = [
    (4 / 3, "4over3"),
    (1.5, "1p5"),
    (2.0, "2"),
    (3.0, "3"),
    (10.0, "10"),
    (1.25, "1p25"),
    (1.2, "1p2"),
]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro(summary: dict[str, dict[str, float]]) -> float:
    return summary["*** All Relations ***"]["macro-f1"]


def relation_f1(summary: dict[str, dict[str, float]], relation: str) -> float:
    return summary[relation]["macro-f1"]


def parse_relations(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def parse_ratio(raw: str) -> tuple[float, str]:
    if ":" in raw:
        name, value = raw.split(":", 1)
        return float(value), name
    value = float(raw)
    return value, raw.replace(".", "p")


def prune_rows(
    rows0: list[dict[str, Any]],
    *,
    relations: tuple[str, ...],
    target: float,
    drop: str,
    tolerance: float,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    rows = copy.deepcopy(rows0)
    changes: list[dict[str, str]] = []
    for row in rows:
        if row["Relation"] not in relations:
            continue
        objects = [str(obj) for obj in row.get("ObjectEntities", [])]
        values = []
        for index, obj in enumerate(objects):
            parsed = parse_float(obj)
            if parsed is not None and parsed > 0:
                values.append((index, obj, parsed))

        drop_indexes: set[int] = set()
        for left, right in itertools.combinations(values, 2):
            i, _, vi = left
            j, _, vj = right
            ratio = max(vi, vj) / min(vi, vj)
            if abs(ratio - target) / target > tolerance:
                continue
            if drop == "smaller":
                drop_indexes.add(i if vi < vj else j)
            elif drop == "larger":
                drop_indexes.add(i if vi > vj else j)
            else:
                raise ValueError(drop)

        if not drop_indexes:
            continue
        new_objects = [obj for index, obj in enumerate(objects) if index not in drop_indexes]
        if new_objects == objects:
            continue
        row["ObjectEntities"] = new_objects
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "old": "|".join(objects),
                "new": "|".join(new_objects),
                "dropped": "|".join(objects[index] for index in sorted(drop_indexes)),
            }
        )
    return rows, changes


def write_candidate(
    out_dir: Path,
    stem: str,
    rows: list[dict[str, Any]],
    summary: dict[str, dict[str, float]],
    changes: list[dict[str, str]],
) -> dict[str, str]:
    output = out_dir / f"{stem}.jsonl"
    summary_path = out_dir / f"{stem}.summary.json"
    changes_path = out_dir / f"{stem}.changes.tsv"
    write_jsonl(output, rows)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    with changes_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["SubjectEntity", "Relation", "old", "new", "dropped"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(changes)
    return {
        "output": str(output),
        "output_sha256": file_sha(output),
        "summary": str(summary_path),
        "summary_sha256": file_sha(summary_path),
        "changes": str(changes_path),
        "changes_sha256": file_sha(changes_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relations", action="append", default=[])
    parser.add_argument("--ratios", nargs="*", default=[])
    parser.add_argument("--tolerances", type=float, nargs="*", default=[0.005, 0.01, 0.02, 0.05])
    parser.add_argument("--drops", nargs="*", default=["smaller", "larger"])
    parser.add_argument("--write-top", type=int, default=3)
    parser.add_argument("--write-nonnegative-only", action="store_true")
    args = parser.parse_args()

    relations_list = [parse_relations(raw) for raw in args.relations]
    if not relations_list:
        relations_list = [("hasArea",), ("hasCapacity",), ("hasArea", "hasCapacity")]
    ratios = [parse_ratio(raw) for raw in args.ratios] if args.ratios else DEFAULT_RATIOS

    rows0 = read_jsonl(args.input)
    gold = read_jsonl(args.gold) if args.gold.exists() else None
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_summary = evaluate_predictions(rows0, gold) if gold is not None else None
    base_macro = macro(base_summary) if base_summary is not None else None
    report: dict[str, Any] = {
        "input": str(args.input),
        "gold": str(args.gold),
        "base_macro_f1": base_macro,
        "base_relation_f1": {
            relation: relation_f1(base_summary, relation)
            for relation in ["hasArea", "hasCapacity"]
        }
        if base_summary is not None
        else None,
        "runs": [],
    }

    generated = []
    for relations in relations_list:
        for target, name in ratios:
            for drop in args.drops:
                for tolerance in args.tolerances:
                    rows, changes = prune_rows(
                        rows0,
                        relations=relations,
                        target=target,
                        drop=drop,
                        tolerance=tolerance,
                    )
                    if not changes:
                        continue
                    summary = evaluate_predictions(rows, gold) if gold is not None else None
                    result = {
                        "relations": list(relations),
                        "target": target,
                        "name": name,
                        "drop": drop,
                        "tolerance": tolerance,
                        "changed_rows": len(changes),
                        "dropped_values": sum(len(change["dropped"].split("|")) for change in changes),
                        "macro_f1": macro(summary) if summary is not None else None,
                        "hasArea_f1": relation_f1(summary, "hasArea") if summary is not None else None,
                        "hasCapacity_f1": relation_f1(summary, "hasCapacity") if summary is not None else None,
                        "delta_macro_f1": macro(summary) - base_macro
                        if summary is not None and base_macro is not None
                        else None,
                        "sample_changes": changes[:10],
                    }
                    generated.append((result, rows, summary, changes))

    generated.sort(
        key=lambda item: (
            item[0]["macro_f1"] if item[0]["macro_f1"] is not None else -999,
            item[0]["hasArea_f1"] if item[0]["hasArea_f1"] is not None else -999,
            item[0]["hasCapacity_f1"] if item[0]["hasCapacity_f1"] is not None else -999,
        ),
        reverse=True,
    )

    written = 0
    for result, rows, summary, changes in generated:
        if written >= args.write_top:
            break
        if args.write_nonnegative_only and (result["delta_macro_f1"] is None or result["delta_macro_f1"] < 0):
            continue
        stem = (
            f"rank{written + 1}_{'_'.join(result['relations'])}_{result['name']}_"
            f"{result['drop']}_tol{str(result['tolerance']).replace('.', 'p')}"
        )
        result.update(write_candidate(args.output_dir, stem, rows, summary or {}, changes))
        written += 1

    report["runs"] = [result for result, _, __, ___ in generated]
    report_path = args.output_dir / "numeric_ratio_child_prune_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), "sha256": file_sha(report_path), "best": report["runs"][:10]}, indent=2))


if __name__ == "__main__":
    main()
