#!/usr/bin/env python3
"""Audit whether residual award candidate strings represent new gold entities or aliases."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from export_award_roundtrip_verifier_gate import EXCLUDE, PATTERNS
from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    paths = sorted({path for pattern in PATTERNS for path in Path(".").glob(pattern)})
    paths = [path for path in paths if not any(token in path.name for token in EXCLUDE)]
    base = {
        row["SubjectEntity"]: canonical_objects(row)
        for row in read_jsonl(args.base) if row.get("Relation") == "awardWonBy"
    }
    gold_rows = {
        row["SubjectEntity"]: row for row in read_jsonl(args.gold)
        if row.get("Relation") == "awardWonBy"
    }

    candidates = defaultdict(dict)
    candidate_sources = defaultdict(lambda: defaultdict(set))
    for path in paths:
        for row in read_jsonl(path):
            if row.get("Relation") != "awardWonBy":
                continue
            subject = row["SubjectEntity"]
            for value in canonical_objects(row):
                norm = normalize_string(value)
                candidates[subject].setdefault(norm, value)
                candidate_sources[subject][norm].add(str(path))

    audit = []
    summary = {}
    for subject, values in candidates.items():
        groups = gold_rows[subject].get("ObjectEntities", [])
        alias_to_group = {}
        for group_index, group in enumerate(groups):
            aliases = group if isinstance(group, list) else [group]
            for alias in aliases:
                alias_to_group[normalize_string(str(alias))] = group_index
        covered_groups = {
            alias_to_group[normalize_string(value)]
            for value in base.get(subject, [])
            if normalize_string(value) in alias_to_group
        }
        counts = defaultdict(int)
        for norm, value in values.items():
            if norm in {normalize_string(item) for item in base.get(subject, [])}:
                kind = "exact_base_string"
            elif norm not in alias_to_group:
                kind = "not_gold"
            elif alias_to_group[norm] in covered_groups:
                kind = "alias_of_covered_gold_entity"
            else:
                kind = "new_gold_entity"
            counts[kind] += 1
            audit.append({
                "SubjectEntity": subject,
                "candidate": value,
                "kind": kind,
                "gold_group_index": alias_to_group.get(norm),
                "source_support": len(candidate_sources[subject][norm]),
                "sources": sorted(candidate_sources[subject][norm]),
            })
        summary[subject] = dict(counts)

    write_jsonl(args.output_dir / "audit.jsonl", audit)
    report = {
        "base": str(args.base),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "gold": str(args.gold),
        "source_files": len(paths),
        "candidates": len(audit),
        "counts": {
            kind: sum(row["kind"] == kind for row in audit)
            for kind in (
                "exact_base_string", "alias_of_covered_gold_entity", "new_gold_entity", "not_gold"
            )
        },
        "per_subject": summary,
        "residual_by_source_support": {
            str(support): {
                kind: sum(
                    row["kind"] == kind and row["source_support"] >= support
                    for row in audit
                )
                for kind in ("alias_of_covered_gold_entity", "new_gold_entity", "not_gold")
            }
            for support in range(1, 11)
        },
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
