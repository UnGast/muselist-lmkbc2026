#!/usr/bin/env python3
"""Cross-fit uncertainty-gated unions over provenance-deduplicated candidates."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, load_official_evaluator, read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold_rows = list(read_jsonl(args.gold))
    base_rows = [r for r in read_jsonl(args.base) if r.get("Relation") == "hasCapacity"]
    subjects = [r["SubjectEntity"] for r in base_rows]
    base = {r["SubjectEntity"]: canonical_objects(r) for r in base_rows}
    audit = {r["SubjectEntity"]: r for r in read_jsonl(args.candidate_audit)}

    policies = []
    for min_distinct in (2, 3, 4, 5, 6, 8, 10):
        for max_base_support in (0, 1, 2, 3, 4, 6, 8, 12, 99):
            for min_alt_support in (1, 2, 3, 4, 6):
                for max_margin in (-4, -2, 0, 1, 2, 4, 99):
                    for alternates in (1, 2, 3):
                        policies.append((min_distinct, max_base_support, min_alt_support, max_margin, alternates))

    def predict(policy: tuple[int, int, int, int, int]) -> list[dict]:
        min_distinct, max_base_support, min_alt_support, max_margin, alternate_count = policy
        rows = []
        for subject in subjects:
            item = audit[subject]
            b = list(base.get(subject, []))
            base_set = set(b)
            values = item["values"]
            support = {str(v["value"]): int(v.get("family_support", 0)) for v in values}
            ranked_alt = sorted(
                (str(v["value"]) for v in values if str(v["value"]) not in base_set),
                key=lambda value: (-support[value], float(value), value),
            )
            base_support = max((support.get(v, 0) for v in b), default=0)
            alt_support = support.get(ranked_alt[0], 0) if ranked_alt else 0
            uncertain = (
                len(values) >= min_distinct and base_support <= max_base_support
                and alt_support >= min_alt_support and base_support - alt_support <= max_margin
            )
            chosen = b + ranked_alt[:alternate_count] if uncertain else b
            seen = set()
            chosen = [v for v in chosen if not (v in seen or seen.add(v))]
            rows.append({"SubjectEntity": subject, "Relation": "hasCapacity", "ObjectEntities": chosen})
        return rows

    official = load_official_evaluator()
    matching_gold = [r for r in gold_rows if r.get("Relation") == "hasCapacity" and r.get("SubjectEntity") in set(subjects)]
    configs = []
    seen_signatures = set()
    for policy in policies:
        rows = predict(policy)
        signature = tuple(tuple(canonical_objects(r)) for r in rows)
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        scores = official.evaluate_per_sr_pair(rows, matching_gold, official.RELATION_TYPE)
        configs.append({
            "policy": policy, "predictions": rows, "row_scores": {r["SubjectEntity"]: r for r in scores},
            "sum_f1": sum(r["f1"] for r in scores), "sum_p": sum(r["p"] for r in scores),
            "changes": sum(canonical_objects(r) != base.get(r["SubjectEntity"], []) for r in rows),
        })
    configs.sort(key=lambda c: (-c["sum_f1"], c["changes"], -c["sum_p"], c["policy"]))
    best = configs[0]
    best_path = args.output_dir / "best_in_sample.predictions.jsonl"
    write_jsonl(best_path, best["predictions"])

    loo = []
    selected = Counter()
    for held in subjects:
        candidates = sorted(
            configs,
            key=lambda c: (
                -(c["sum_f1"] - c["row_scores"][held]["f1"]), c["changes"],
                -(c["sum_p"] - c["row_scores"][held]["p"]), c["policy"],
            ),
        )
        chosen = candidates[0]
        loo.append(next(r for r in chosen["predictions"] if r["SubjectEntity"] == held))
        selected[str(chosen["policy"])] += 1
    loo_path = args.output_dir / "leave_one_subject_out.predictions.jsonl"
    write_jsonl(loo_path, loo)
    report = {
        "subjects": len(subjects), "unique_policies": len(configs),
        "base": evaluate_matching_predictions(base_rows, gold_rows)["hasCapacity"],
        "best_in_sample": {"policy": best["policy"], "macro_f1": best["sum_f1"] / len(subjects),
                           "macro_p": best["sum_p"] / len(subjects), "changes": best["changes"], "predictions": str(best_path)},
        "leave_one_subject_out": evaluate_matching_predictions(loo, gold_rows)["hasCapacity"],
        "loo_selected": dict(selected.most_common()), "loo_predictions": str(loo_path),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
