#!/usr/bin/env python3
"""Apply pairwise consensus across generic and specialist award identity views."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, load_official_evaluator, read_jsonl, write_jsonl


def parse(raw: str) -> list[list[int]]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return []
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
    groups = value.get("duplicate_index_groups", []) if isinstance(value, dict) else []
    return groups if isinstance(groups, list) else []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--responses", action="append", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--minimum", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    votes = defaultdict(Counter)
    view_counts = Counter()
    for path in args.responses:
        for row in read_jsonl(path):
            subject = row["SubjectEntity"]
            values = row.get("reference_names", [])
            view = row.get("variant", path.name)
            view_counts[view] += 1
            pairs = set()
            for group in parse(str(row.get("raw", ""))):
                if not isinstance(group, list):
                    continue
                indices = sorted({item for item in group if isinstance(item, int) and 0 <= item < len(values)})
                pairs.update(itertools.combinations(indices, 2))
            for pair in pairs:
                votes[subject][pair] += 1
    base = [row for row in read_jsonl(args.base) if row.get("Relation") == "awardWonBy"]
    selected = []
    changes = []
    for row in base:
        values = canonical_objects(row)
        parent = list(range(len(values)))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
        accepted_pairs = []
        for pair, support in votes[row["SubjectEntity"]].items():
            if support >= args.minimum:
                union(*pair)
                accepted_pairs.append({"indices": list(pair), "support": support})
        keep = []
        seen_roots = set()
        removed = []
        for index, value in enumerate(values):
            root = find(index)
            if root in seen_roots:
                removed.append(value)
            else:
                seen_roots.add(root)
                keep.append(value)
        selected.append({"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy", "ObjectEntities": keep})
        if removed:
            changes.append({"SubjectEntity": row["SubjectEntity"], "accepted_pairs": accepted_pairs, "removed": removed})
    output = args.output_dir / "predictions.jsonl"
    write_jsonl(output, selected)
    write_jsonl(args.output_dir / "changes.jsonl", changes)
    gold = [row for row in read_jsonl(args.gold) if row.get("Relation") == "awardWonBy"]
    base_score = evaluate_matching_predictions(base, gold)["awardWonBy"]
    selected_score = evaluate_matching_predictions(selected, gold)["awardWonBy"]
    evaluator = load_official_evaluator(); gold_by = {row["SubjectEntity"]: row for row in gold}
    deltas = []
    for old, new in zip(base, selected):
        truth = gold_by[old["SubjectEntity"]]
        old_f1 = evaluator.evaluate_per_sr_pair([old], [truth], evaluator.RELATION_TYPE)[0]["f1"]
        new_f1 = evaluator.evaluate_per_sr_pair([new], [truth], evaluator.RELATION_TYPE)[0]["f1"]
        deltas.append({"SubjectEntity": old["SubjectEntity"], "delta": new_f1-old_f1})
    report = {
        "minimum_view_support": args.minimum,
        "view_counts": dict(view_counts),
        "base": base_score,
        "selected": selected_score,
        "changed_rows": len(changes),
        "removed": sum(len(row["removed"]) for row in changes),
        "per_subject_deltas": deltas,
        "passes": selected_score["macro-f1"] > base_score["macro-f1"] and all(row["delta"] >= 0 for row in deltas),
        "response_hashes": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.responses},
        "predictions_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
