#!/usr/bin/env python3
"""Apply one fixed numeric-choice signal to predictions.

This is for reproducible leaderboard probes: the policy must be chosen before
running on hidden/test rows, and the script records changed rows plus hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, parse_float, read_jsonl, write_jsonl
from numeric_choice_signal_diagnostic import parse_response_choices


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def numeric_key(value: Any) -> str | None:
    parsed = parse_float(value)
    if parsed is None or parsed <= 0:
        return None
    return str(int(parsed)) if abs(parsed - round(parsed)) < 1e-9 else f"{parsed:.8g}"


def response_choice_map(responses: Path, min_count: int) -> dict[tuple[str, str], str]:
    counts: dict[tuple[str, str], dict[str, int]] = {}
    display: dict[tuple[str, str], dict[str, str]] = {}
    for row in read_jsonl(responses):
        row_key = (row["SubjectEntity"], row["Relation"])
        counts.setdefault(row_key, {})
        display.setdefault(row_key, {})
        for choice in parse_response_choices(row):
            nk = numeric_key(choice)
            if nk is None:
                continue
            counts[row_key][nk] = counts[row_key].get(nk, 0) + 1
            display[row_key][nk] = str(choice)

    selected = {}
    for row_key, counter in counts.items():
        if not counter:
            continue
        nk, count = sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0]
        if count >= min_count:
            selected[row_key] = display[row_key][nk]
    return selected


def predicate_matches(old: list[str], choice: str, predicate: str) -> bool:
    choice_num = parse_float(choice)
    numbers = [parse_float(value) for value in old]
    numbers = [number for number in numbers if number is not None]
    if not old or choice_num is None or not numbers:
        return False
    if predicate == "choice_is_first":
        return numeric_key(choice) == numeric_key(old[0])
    if predicate == "choice_is_last":
        return numeric_key(choice) == numeric_key(old[-1])
    if predicate == "choice_is_min":
        return choice_num == min(numbers)
    if predicate == "choice_is_max":
        return choice_num == max(numbers)
    if predicate == "two_candidates":
        return len(old) == 2
    if predicate == "three_plus_candidates":
        return len(old) >= 3
    raise ValueError(f"Unsupported predicate: {predicate}")


def apply_mode(old: list[str], choice: str, mode: str) -> list[str]:
    if mode == "replace_selected":
        return [choice]
    if mode == "keep_selected_drop_others":
        return [value for value in old if numeric_key(value) == numeric_key(choice)] or old
    if mode == "drop_selected":
        return [value for value in old if numeric_key(value) != numeric_key(choice)] or old
    raise ValueError(f"Unsupported mode: {mode}")


def write_changes(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["SubjectEntity", "Relation", "predicate", "mode", "old", "choice", "new"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_zip(jsonl_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, arcname="submission.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relation", choices=["hasArea", "hasCapacity"], required=True)
    parser.add_argument(
        "--predicate",
        choices=[
            "choice_is_first",
            "choice_is_last",
            "choice_is_min",
            "choice_is_max",
            "two_candidates",
            "three_plus_candidates",
        ],
        required=True,
    )
    parser.add_argument(
        "--mode",
        choices=["replace_selected", "keep_selected_drop_others", "drop_selected"],
        required=True,
    )
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--changes", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    rows = deepcopy(read_jsonl(args.baseline))
    choices = response_choice_map(args.responses, args.min_count)
    changes = []

    for row in rows:
        if row.get("Relation") != args.relation:
            continue
        choice = choices.get(key(row))
        if not choice:
            continue
        old = canonical_objects(row)
        if not predicate_matches(old, choice, args.predicate):
            continue
        new = apply_mode(old, choice, args.mode)
        if new == old:
            continue
        row["ObjectEntities"] = new
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "predicate": args.predicate,
                "mode": args.mode,
                "old": "|".join(old),
                "choice": choice,
                "new": "|".join(new),
            }
        )

    write_jsonl(args.output, rows)
    changes_path = args.changes or args.output.with_suffix(".changes.tsv")
    write_changes(changes_path, changes)
    summary_path = None
    summary = None
    if args.gold:
        summary_path = args.output.with_suffix(".summary.json")
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    if args.zip:
        write_zip(args.output, args.zip)

    report = {
        "baseline": str(args.baseline),
        "responses": str(args.responses),
        "output": str(args.output),
        "changes": str(changes_path),
        "summary": str(summary_path) if summary_path else "",
        "zip": str(args.zip) if args.zip else "",
        "relation": args.relation,
        "predicate": args.predicate,
        "mode": args.mode,
        "min_count": args.min_count,
        "changed_rows": len(changes),
        "macro_f1": summary["*** All Relations ***"]["macro-f1"] if summary else None,
        "relation_f1": summary[args.relation]["macro-f1"] if summary else None,
        "relation_p": summary[args.relation]["macro-p"] if summary else None,
        "relation_r": summary[args.relation]["macro-r"] if summary else None,
        "sha256": {
            "baseline": sha256(args.baseline),
            "responses": sha256(args.responses),
            "output": sha256(args.output),
            "changes": sha256(changes_path),
            **({"summary": sha256(summary_path)} if summary_path else {}),
            **({"zip": sha256(args.zip)} if args.zip else {}),
        },
    }
    report_path = args.report or args.output.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"report": str(report_path), "changed_rows": len(changes), "macro_f1": report["macro_f1"], "sha256": report["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
