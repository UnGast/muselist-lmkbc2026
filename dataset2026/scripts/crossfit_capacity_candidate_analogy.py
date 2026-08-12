#!/usr/bin/env python3
"""Choose among subject-specific capacity candidates using train analogies.

Unlike continuous regression, this never invents a number: it ranks only values
already elicited for the target subject.  Evidence comes from released-train
venues in other stable folds whose gold capacity is equal or nearby in log-space.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from crossfit_capacity_analogical_regression import grams, parse_profile, profile_matrix, tfidf_matrix
from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, read_jsonl, write_jsonl


def fold(subject: str, n: int = 5) -> int:
    return int.from_bytes(hashlib.sha256(subject.encode()).digest()[:8], "big") % n


def number(value: object) -> float:
    try:
        return float(str(value).replace(",", ""))
    except Exception:
        return 0.0


def norm(value: object) -> str:
    value = number(value)
    return format(value, ".12g") if value else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate-audit", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gold_rows = list(read_jsonl(args.gold))
    base_rows = [r for r in read_jsonl(args.base) if r.get("Relation") == "hasCapacity"]
    subjects = [r["SubjectEntity"] for r in base_rows]
    subject_set = set(subjects)
    base = {r["SubjectEntity"]: [norm(v) for v in canonical_objects(r) if number(v)] for r in base_rows}
    gold = {
        r["SubjectEntity"]: [norm(v) for v in canonical_objects(r) if number(v)]
        for r in gold_rows if r.get("Relation") == "hasCapacity" and r["SubjectEntity"] in subject_set
    }
    audit = {r["SubjectEntity"]: r for r in read_jsonl(args.candidate_audit)}
    candidates = {
        s: sorted({norm(v["value"]) for v in audit[s]["values"] if number(v["value"])} | set(base.get(s, [])), key=number)
        for s in subjects
    }
    provenance = {
        s: {norm(v["value"]): v for v in audit[s]["values"] if number(v["value"])} for s in subjects
    }
    profiles = {r["SubjectEntity"]: parse_profile(raw_content(r)) for r in read_jsonl(args.profiles)}
    y = np.asarray([math.log(number(gold[s][0])) for s in subjects])

    # Many parameter tuples induce exactly the same row decisions. Keep only
    # the lexicographically first representative of each unique prediction
    # signature so strict LOO selection remains exact but compact.
    configuration_by_signature = {}
    for text_mode in ("word", "char", "hybrid"):
        text = tfidf_matrix(subjects, text_mode)
        prof = profile_matrix(subjects, profiles)
        for profile_weight in (0.0, 0.25, 0.5, 1.0, 2.0):
            similarity = text @ text.T + profile_weight * (prof @ prof.T)
            for bandwidth in (0.01, 0.05, 0.10, 0.20, 0.35, 0.60):
                for neighbors in (1, 3, 5, 10, 20, 40):
                    evidence = {}
                    for i, subject in enumerate(subjects):
                        allowed = [j for j, other in enumerate(subjects) if fold(other) != fold(subject)]
                        allowed.sort(key=lambda j: (-similarity[i, j], subjects[j]))
                        allowed = allowed[:neighbors]
                        scores = {}
                        for value in candidates[subject]:
                            lv = math.log(number(value))
                            scores[value] = float(sum(
                                max(similarity[i, j], 0.0) * math.exp(-0.5 * ((lv - y[j]) / bandwidth) ** 2)
                                for j in allowed
                            ))
                        evidence[subject] = scores
                    for source_bonus in (0.0, 0.01, 0.03, 0.10, 0.30):
                        ranked = {}
                        for subject in subjects:
                            def score(value: str) -> tuple[float, int, int, float]:
                                p = provenance[subject].get(value, {})
                                mech = int(p.get("mechanism_support", 0))
                                fam = int(p.get("family_support", 0))
                                total = evidence[subject][value] + source_bonus * math.log1p(mech)
                                return total, mech, fam, -number(value)
                            ranked[subject] = sorted(candidates[subject], key=score, reverse=True)
                        for min_evidence in (0.0, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20):
                            for margin in (0.0, 0.02, 0.05, 0.10, 0.20, 0.40):
                                predictions = []
                                for subject in subjects:
                                    choice = ranked[subject][0]
                                    choice_score = evidence[subject][choice] + source_bonus * math.log1p(provenance[subject].get(choice, {}).get("mechanism_support", 0))
                                    base_score = max((
                                        evidence[subject].get(v, 0.0) + source_bonus * math.log1p(provenance[subject].get(v, {}).get("mechanism_support", 0))
                                        for v in base.get(subject, [])
                                    ), default=0.0)
                                    change = choice not in set(base.get(subject, [])) and choice_score >= min_evidence and choice_score - base_score >= margin
                                    values = [choice] if change else base.get(subject, [])
                                    predictions.append({"SubjectEntity": subject, "Relation": "hasCapacity", "ObjectEntities": values})
                                signature = tuple(tuple(r["ObjectEntities"]) for r in predictions)
                                if signature in configuration_by_signature:
                                    continue
                                result = evaluate_matching_predictions(predictions, gold_rows)["hasCapacity"]
                                changes = sum(set(canonical_objects(r)) != set(base.get(r["SubjectEntity"], [])) for r in predictions)
                                configuration_by_signature[signature] = {
                                    "text_mode": text_mode, "profile_weight": profile_weight, "bandwidth": bandwidth,
                                    "neighbors": neighbors, "source_bonus": source_bonus, "min_evidence": min_evidence,
                                    "margin": margin, "macro_f1": result["macro-f1"], "precision": result["macro-p"],
                                    "recall": result["macro-r"], "changes": changes, "predictions": predictions,
                                }

    configurations = list(configuration_by_signature.values())
    configurations.sort(key=lambda r: (-r["macro_f1"], r["changes"], -r["precision"], r["text_mode"], r["profile_weight"]))
    best = configurations[0]
    best_path = args.output_dir / "best_oof.predictions.jsonl"
    write_jsonl(best_path, best["predictions"])

    # Cache official per-row p/r/f1. Leave-one-subject-out selection can then
    # subtract the held row from totals instead of invoking the evaluator for
    # every configuration-fold pair.
    official = __import__("lmkbc_utils").load_official_evaluator()
    gold_by_subject = {
        r["SubjectEntity"]: r for r in gold_rows
        if r.get("Relation") == "hasCapacity" and r.get("SubjectEntity") in subject_set
    }
    for config in configurations:
        scores = official.evaluate_per_sr_pair(
            config["predictions"], [gold_by_subject[s] for s in subjects], official.RELATION_TYPE
        )
        config["row_scores"] = {r["SubjectEntity"]: r for r in scores}
        config["sum_f1"] = sum(r["f1"] for r in scores)
        config["sum_p"] = sum(r["p"] for r in scores)

    # A held row can alter a configuration's total by at most one point, so a
    # configuration more than one total-F1 point behind the best can never win
    # any leave-one-out fold.
    best_sum = max(config["sum_f1"] for config in configurations)
    loo_configurations = [config for config in configurations if config["sum_f1"] >= best_sum - 1.0 - 1e-12]

    # Leave-one-subject-out selection over the already out-of-fold predictions.
    loo = []
    selections = Counter()
    for held in subjects:
        candidates_config = []
        for config in loo_configurations:
            held_score = config["row_scores"][held]
            train_f1 = (config["sum_f1"] - held_score["f1"]) / (len(subjects) - 1)
            train_p = (config["sum_p"] - held_score["p"]) / (len(subjects) - 1)
            candidates_config.append((train_f1, -config["changes"], train_p, config))
        selected = max(candidates_config, key=lambda item: item[:3])[3]
        row = next(r for r in selected["predictions"] if r["SubjectEntity"] == held)
        loo.append(row)
        key = json.dumps({k: selected[k] for k in ("text_mode", "profile_weight", "bandwidth", "neighbors", "source_bonus", "min_evidence", "margin")}, sort_keys=True)
        selections[key] += 1
    loo_result = evaluate_matching_predictions(loo, gold_rows)["hasCapacity"]
    loo_path = args.output_dir / "leave_one_subject_out.predictions.jsonl"
    write_jsonl(loo_path, loo)

    summaries = []
    hidden_keys = {"predictions", "row_scores", "sum_f1", "sum_p"}
    for config in configurations[:100]:
        summaries.append({k: v for k, v in config.items() if k not in hidden_keys})
    best_summary = {k: v for k, v in best.items() if k not in hidden_keys}
    report = {
        "subjects": len(subjects), "candidate_values": sum(len(v) for v in candidates.values()),
        "unique_prediction_policies": len(configurations), "loo_competitive_policies": len(loo_configurations),
        "base": evaluate_matching_predictions(base_rows, gold_rows)["hasCapacity"],
        "best_oof": {**best_summary, "predictions": str(best_path)},
        "leave_one_subject_out": loo_result, "loo_selected": dict(selections.most_common()),
        "top100": summaries, "loo_predictions": str(loo_path),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("subjects", "candidate_values", "base", "best_oof", "leave_one_subject_out", "loo_selected")}, indent=2))


if __name__ == "__main__":
    main()
