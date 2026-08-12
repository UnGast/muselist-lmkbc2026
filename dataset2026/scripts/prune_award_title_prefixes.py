#!/usr/bin/env python3
"""Diagnostic title-prefix pruning for award recipient predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from lmkbc_utils import canonical_objects, evaluate_predictions, format_score_table, read_jsonl, write_jsonl


TITLE_PREFIX_RE = re.compile(r"^(?:Pope|King|Queen|Prince|Princess|Sir|Dame|President)\s+\S", re.I)
POPE_PREFIX_RE = re.compile(r"^Pope\s+\S", re.I)
HONORARY_SUBJECT_RE = re.compile(r"\bhonorary\s+(?:doctor|membership|member|fellow)", re.I)
FELLOW_SUBJECT_RE = re.compile(r"\b(?:fellow|fellowship)\b", re.I)


def has_title_prefix(value: str) -> bool:
    return bool(TITLE_PREFIX_RE.search(value.strip()))


def has_pope_prefix(value: str) -> bool:
    return bool(POPE_PREFIX_RE.search(value.strip()))


def bare_after_title(value: str) -> str:
    return re.sub(r"^(?:Pope|King|Queen|Prince|Princess|Sir|Dame|President)\s+", "", value.strip(), flags=re.I)


def policy_drop_honorary_title(subject: str, value: str, row_values: list[str]) -> bool:
    return bool(HONORARY_SUBJECT_RE.search(subject) and has_title_prefix(value))


def policy_drop_honorary_pope(subject: str, value: str, row_values: list[str]) -> bool:
    return bool(HONORARY_SUBJECT_RE.search(subject) and has_pope_prefix(value))


def policy_drop_honorary_or_fellow_title(subject: str, value: str, row_values: list[str]) -> bool:
    return bool((HONORARY_SUBJECT_RE.search(subject) or FELLOW_SUBJECT_RE.search(subject)) and has_title_prefix(value))


def policy_drop_title_when_bare_duplicate(subject: str, value: str, row_values: list[str]) -> bool:
    if not has_title_prefix(value):
        return False
    bare = bare_after_title(value).casefold()
    return any(other.strip().casefold() == bare for other in row_values)


POLICIES: dict[str, Callable[[str, str, list[str]], bool]] = {
    "drop_honorary_title_prefixes": policy_drop_honorary_title,
    "drop_honorary_pope_prefixes": policy_drop_honorary_pope,
    "drop_honorary_or_fellow_title_prefixes": policy_drop_honorary_or_fellow_title,
    "drop_title_if_bare_duplicate": policy_drop_title_when_bare_duplicate,
}


def apply_policy(rows: list[dict[str, Any]], policy: Callable[[str, str, list[str]], bool]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = deepcopy(rows)
    changes: list[dict[str, Any]] = []
    for row in out:
        if row["Relation"] != "awardWonBy":
            continue
        old_objects = canonical_objects(row)
        dropped = [obj for obj in old_objects if policy(row["SubjectEntity"], obj, old_objects)]
        if not dropped:
            continue
        row["ObjectEntities"] = [obj for obj in old_objects if obj not in dropped]
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "dropped_count": len(dropped),
                "dropped": "|".join(dropped),
                "old": "|".join(old_objects),
                "new": "|".join(row["ObjectEntities"]),
            }
        )
    return out, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_rows = read_jsonl(args.input)
    gold_rows = read_jsonl(args.gold) if args.gold.exists() else None
    report: dict[str, Any] = {
        "input": str(args.input),
        "gold": str(args.gold),
        "variants": {},
    }

    for name, policy in POLICIES.items():
        rows, changes = apply_policy(base_rows, policy)
        output = args.output_dir / f"{name}.jsonl"
        write_jsonl(output, rows)
        summary = evaluate_predictions(rows, gold_rows) if gold_rows is not None else None
        summary_path = output.with_suffix(".summary.json")
        if summary is not None:
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        changes_path = output.with_suffix(".changes.tsv")
        with changes_path.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["SubjectEntity", "dropped_count", "dropped", "old", "new"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(changes)
        report["variants"][name] = {
            "output": str(output),
            "summary": str(summary_path) if summary is not None else None,
            "changes": str(changes_path),
            "changed_rows": len(changes),
            "dropped_values": sum(int(change["dropped_count"]) for change in changes),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "macro_f1": summary["*** All Relations ***"]["macro-f1"] if summary is not None else None,
            "award_f1": summary["awardWonBy"]["macro-f1"] if summary is not None else None,
            "award_p": summary["awardWonBy"]["macro-p"] if summary is not None else None,
            "award_r": summary["awardWonBy"]["macro-r"] if summary is not None else None,
        }
        print(f"\n{name}")
        if summary is not None:
            print(format_score_table(summary))
        else:
            print("No gold file available; wrote changed-row audit only.")
        print(f"Changed rows: {len(changes)}")
        print(f"SHA-256: {report['variants'][name]['sha256']}")

    report_path = args.output_dir / "award_title_prefix_diagnostic_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {report_path}")
    print(f"Report SHA-256: {hashlib.sha256(report_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
