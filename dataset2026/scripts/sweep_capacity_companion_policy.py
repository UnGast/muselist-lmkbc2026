#!/usr/bin/env python3
"""Score fixed policies from capacity companion-verifier keep/drop responses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_key(value: Any) -> str | None:
    parsed = parse_float(value)
    if parsed is None or parsed <= 0:
        return None
    return str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else f"{parsed:.8g}"


def parse_drop_values(row: dict[str, Any]) -> list[str]:
    allowed = {numeric_key(value): str(value) for value in row.get("candidate_values", []) if numeric_key(value) is not None}
    text = raw_content(row).strip()
    match = JSON_RE.search(text)
    if match:
        text = match.group(0)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {}
    raw_drop = parsed.get("drop", []) if isinstance(parsed, dict) else []
    if isinstance(raw_drop, str):
        raw_drop = [raw_drop]
    out: list[str] = []
    seen: set[str] = set()
    for value in raw_drop if isinstance(raw_drop, list) else []:
        nk = numeric_key(value)
        if nk is None or nk not in allowed or nk in seen:
            continue
        seen.add(nk)
        out.append(allowed[nk])
    return out


def import_drop_votes(responses: Path, min_count: int) -> dict[tuple[str, str], set[str]]:
    votes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in read_jsonl(responses):
        row_key = (row["SubjectEntity"], row["Relation"])
        for value in parse_drop_values(row):
            votes[row_key][value] += 1
    return {
        row_key: {value for value, count in counter.items() if count >= min_count}
        for row_key, counter in votes.items()
        if any(count >= min_count for count in counter.values())
    }


def write_changes(path: Path, changes: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["SubjectEntity", "old", "new", "drop_values", "policy"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(changes)


def apply_drop_policy(rows: list[dict[str, Any]], drops: dict[tuple[str, str], set[str]], policy: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = deepcopy(rows)
    changes: list[dict[str, Any]] = []
    for row in out:
        if row.get("Relation") != "hasCapacity":
            continue
        drop_values = drops.get(key(row), set())
        if not drop_values:
            continue
        drop_keys = {numeric_key(value) for value in drop_values}
        old = canonical_objects(row)
        if policy not in {"drop_flagged_keep_nonempty", "drop_flagged_allow_empty"}:
            raise ValueError(policy)
        new = [value for value in old if numeric_key(value) not in drop_keys]
        if policy == "drop_flagged_keep_nonempty" and not new:
            new = old
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": "|".join(old),
                    "new": "|".join(new),
                    "drop_values": "|".join(sorted(drop_values)),
                    "policy": policy,
                }
            )
    return out, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-counts", type=int, nargs="*", default=[1, 2, 3])
    args = parser.parse_args()

    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "baseline": str(args.baseline),
        "baseline_sha256": sha256(args.baseline),
        "responses": str(args.responses),
        "responses_sha256": sha256(args.responses),
        "baseline_macro_f1": base_summary["*** All Relations ***"]["macro-f1"],
        "baseline_capacity_f1": base_summary["hasCapacity"]["macro-f1"],
        "runs": [],
    }
    for min_count in args.min_counts:
        drops = import_drop_votes(args.responses, min_count)
        for policy in ["drop_flagged_keep_nonempty", "drop_flagged_allow_empty"]:
            rows, changes = apply_drop_policy(baseline_rows, drops, policy)
            stem = f"capacity_companion_min{min_count}_{policy}"
            output = args.output_dir / f"{stem}.jsonl"
            summary_path = args.output_dir / f"{stem}.summary.json"
            changes_path = args.output_dir / f"{stem}.changes.tsv"
            write_jsonl(output, rows)
            summary = evaluate_predictions(rows, gold_rows)
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
            write_changes(changes_path, changes)
            report["runs"].append(
                {
                    "name": stem,
                    "min_count": min_count,
                    "policy": policy,
                    "flagged_rows": len(drops),
                    "changed_rows": len(changes),
                    "output": str(output),
                    "summary": str(summary_path),
                    "changes": str(changes_path),
                    "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                    "capacity_f1": summary["hasCapacity"]["macro-f1"],
                    "capacity_p": summary["hasCapacity"]["macro-p"],
                    "capacity_r": summary["hasCapacity"]["macro-r"],
                    "sha256": {
                        "output": sha256(output),
                        "summary": sha256(summary_path),
                        "changes": sha256(changes_path),
                    },
                }
            )
    report["runs"].sort(key=lambda row: (row["macro_f1"], row["capacity_f1"]), reverse=True)
    report_path = args.output_dir / "capacity_companion_policy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "report_sha256": sha256(report_path), "top": report["runs"][:6]}, indent=2))


if __name__ == "__main__":
    main()
