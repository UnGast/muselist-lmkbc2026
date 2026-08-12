#!/usr/bin/env python3
"""Prune obvious malformed city-of-death artifacts from prediction JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, read_jsonl, write_jsonl


def is_deathcity_artifact(subject: str, value: str) -> bool:
    normalized_subject = normalize_string(subject)
    normalized_value = normalize_string(value)
    if not normalized_value:
        return True
    if normalized_value == normalized_subject:
        return True
    if "city of death" in normalized_value or "place of death" in normalized_value:
        return True
    if "'s" in value or "’s" in value:
        return True
    subject_tokens = [token for token in normalized_subject.split() if len(token) > 2]
    if len(normalized_value.split()) <= 2 and any(normalized_value == token for token in subject_tokens):
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    changes: list[dict[str, Any]] = []
    for row in rows:
        if row["Relation"] != "personHasCityOfDeath":
            continue
        old = canonical_objects(row)
        new = [value for value in old if not is_deathcity_artifact(row["SubjectEntity"], value)]
        if new != old:
            row["ObjectEntities"] = new
            changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "new": new})

    write_jsonl(args.output, rows)
    changes_path = args.output.with_suffix(".changes.jsonl")
    changes_path.write_text("\n".join(json.dumps(change, ensure_ascii=False) for change in changes) + "\n")
    print(f"Wrote {args.output}")
    print(f"Changed {len(changes)} rows")
    if args.gold:
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        summary_path = args.output.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        print(f"Macro-F1 {summary['*** All Relations ***']['macro-f1']:.10f}")
        print(f"Death F1 {summary['personHasCityOfDeath']['macro-f1']:.10f}")


if __name__ == "__main__":
    main()
