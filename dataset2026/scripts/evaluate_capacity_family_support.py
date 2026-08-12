#!/usr/bin/env python3
"""Evaluate provenance-deduplicated support over saved Muse capacity candidates.

Each top-level experiment directory contributes at most one vote for a value on a
subject, regardless of how many union/pair-policy copies of that value were saved.
Only released-train experiment directories and direct component prediction files
are admitted.  Policy hyperparameters are assessed both in-sample and with
leave-one-subject-out selection.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, read_jsonl, write_jsonl


EXCLUDED_FAMILY_PARTS = (
    "_validation", "_test_", "_meta_", "semantic_profile", "analogical_regression",
    "qwen", "oracle", "ranker",
)
EXCLUDED_FILE_PARTS = (
    "/pair_", "/policy", "/evaluation_exact", "union", "intersection", "fallback",
    "leave_one", "consensus", "baseline", "base.predictions", "oracle.predictions",
    "top_support", "best.crossfit", "crossfit.predictions", "full_selected",
    "report.predictions", "replace_nonempty", "snap_k", "majority", "net_keep",
    "any_keep", "keep_count", "unanimous_keep", "single_firing", "first_firing",
)


def norm(value: str) -> str:
    text = str(value).strip().replace(",", "")
    try:
        number = float(text)
    except ValueError:
        return text
    return format(number, ".12g")


def family(path: Path, root: Path) -> str:
    return path.relative_to(root).parts[0]


def admitted(path: Path, root: Path) -> tuple[bool, str]:
    fam = family(path, root)
    low_fam = fam.casefold()
    low_path = "/" + str(path.relative_to(root)).casefold()
    if not ("train" in low_fam or "fulltrain" in low_fam):
        return False, "not_train"
    if any(token in low_fam for token in EXCLUDED_FAMILY_PARTS):
        return False, "derived_family"
    if any(token in low_path for token in EXCLUDED_FILE_PARTS):
        return False, "derived_file"
    return True, "admitted"


def mechanism(fam: str) -> str:
    """Collapse closely related prompt runs to a coarser independence bucket."""
    name = fam.casefold()
    rules = (
        ("assistant_prefill", "source_prefill"),
        ("reasoning_candidates", "reasoning_pool"),
        ("self_choice", "reasoning_selector"),
        ("top5_choice", "reasoning_selector"),
        ("bracket", "coarse_classification"),
        ("digit", "digit_conditioning"),
        ("representation", "alternate_representation"),
        ("vocabulary", "candidate_vocabulary"),
        ("setwise", "setwise_comparison"),
        ("counteranchor", "counter_anchor"),
        ("calibration_atlas", "calibration_atlas"),
        ("decomposition", "record_decomposition"),
        ("record_key", "record_key"),
        ("wikipedia_slug", "wikipedia_slug"),
        ("qid_url", "qid_url"),
        ("tenant", "tenant_context"),
        ("heritage", "heritage_context"),
        ("native_context", "native_context"),
        ("regional_directory", "regional_directory"),
        ("reverse_capacity", "reverse_association"),
        ("high_context", "high_context"),
        ("relevant_diverse", "diverse_sampling"),
        ("token_probe", "token_probe"),
        ("binary_verifier", "candidate_verifier"),
    )
    for token, label in rules:
        if token in name:
            return label
    return re.sub(r"_(train20|fulltrain|train)_?\d*$", "", name)


def metric(predictions: list[dict], gold_rows: list[dict]) -> dict:
    return evaluate_matching_predictions(predictions, gold_rows)["hasCapacity"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/api_smoke"))
    parser.add_argument("--glob", default="openrouter_muse*capacity*/**/*.predictions.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gold_rows = list(read_jsonl(args.gold))
    base_rows = [r for r in read_jsonl(args.base) if r.get("Relation") == "hasCapacity"]
    subjects = [r["SubjectEntity"] for r in base_rows]
    subject_set = set(subjects)
    base = {r["SubjectEntity"]: [norm(v) for v in canonical_objects(r)] for r in base_rows}
    gold = {
        r["SubjectEntity"]: {norm(v) for v in canonical_objects(r)}
        for r in gold_rows if r.get("Relation") == "hasCapacity" and r["SubjectEntity"] in subject_set
    }

    paths = [Path(p) for p in sorted(glob.glob(str(args.root / args.glob), recursive=True))]
    exclusion_counts: Counter[str] = Counter()
    admitted_paths: list[Path] = []
    for path in paths:
        ok, reason = admitted(path, args.root)
        exclusion_counts[reason] += 1
        if ok:
            admitted_paths.append(path)

    # A family and a coarse mechanism each cast at most one vote per value.
    family_values: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    family_files: dict[str, list[str]] = defaultdict(list)
    for path in admitted_paths:
        fam = family(path, args.root)
        rows = {
            r["SubjectEntity"]: {norm(v) for v in canonical_objects(r)}
            for r in read_jsonl(path)
            if r.get("Relation") == "hasCapacity" and r.get("SubjectEntity") in subject_set
        }
        if not rows:
            exclusion_counts["no_matching_rows"] += 1
            continue
        family_files[fam].append(str(path))
        for subject, values in rows.items():
            family_values[fam][subject].update(values)

    families = sorted(family_files)
    mechanisms = sorted({mechanism(f) for f in families})
    candidates: dict[str, set[str]] = defaultdict(set)
    family_support: dict[str, Counter[str]] = defaultdict(Counter)
    mechanism_support: dict[str, Counter[str]] = defaultdict(Counter)
    view_support: dict[str, Counter[str]] = defaultdict(Counter)
    for fam in families:
        mech = mechanism(fam)
        for subject, values in family_values[fam].items():
            for value in values:
                candidates[subject].add(value)
                family_support[subject][value] += 1
                # View support is capped by unique admitted files, unlike family support.
                view_support[subject][value] += sum(
                    value in {
                        norm(v) for r in read_jsonl(Path(path))
                        if r.get("Relation") == "hasCapacity" and r.get("SubjectEntity") == subject
                        for v in canonical_objects(r)
                    }
                    for path in family_files[fam]
                )
        # Mechanism votes must be calculated after unioning all its families.
    for mech in mechanisms:
        mech_values: dict[str, set[str]] = defaultdict(set)
        for fam in families:
            if mechanism(fam) != mech:
                continue
            for subject, values in family_values[fam].items():
                mech_values[subject].update(values)
        for subject, values in mech_values.items():
            for value in values:
                mechanism_support[subject][value] += 1

    # Always admit the preserved base as a possible no-change action.
    for subject in subjects:
        candidates[subject].update(base.get(subject, []))

    policies = []
    for ranking in ("mechanism", "family"):
        support = mechanism_support if ranking == "mechanism" else family_support
        for minimum in range(1, 9):
            for margin in range(-2, 6):
                for prefer_base_ties in (False, True):
                    policies.append((ranking, minimum, margin, prefer_base_ties))

    def predict(policy: tuple[str, int, int, bool], only_subject: str | None = None) -> list[dict]:
        ranking, minimum, margin, prefer_base_ties = policy
        support = mechanism_support if ranking == "mechanism" else family_support
        output = []
        target_subjects = [only_subject] if only_subject else subjects
        for subject in target_subjects:
            base_values = base.get(subject, [])
            base_set = set(base_values)
            ranked = sorted(
                candidates[subject],
                key=lambda value: (
                    -support[subject][value],
                    -family_support[subject][value],
                    -view_support[subject][value],
                    0 if prefer_base_ties and value in base_set else 1,
                    float(value) if value.replace(".", "", 1).isdigit() else float("inf"),
                    value,
                ),
            )
            choice = ranked[0] if ranked else None
            base_score = max((support[subject][v] for v in base_values), default=0)
            choice_score = support[subject][choice] if choice is not None else 0
            change = (
                choice is not None and choice not in base_set and choice_score >= minimum
                and choice_score - base_score >= margin
            )
            values = [choice] if change else base_values
            output.append({"SubjectEntity": subject, "Relation": "hasCapacity", "ObjectEntities": values})
        return output

    scored = []
    for policy in policies:
        predictions = predict(policy)
        result = metric(predictions, gold_rows)
        changes = sum(
            set(canonical_objects(row)) != set(base.get(row["SubjectEntity"], [])) for row in predictions
        )
        scored.append({
            "policy": {"ranking": policy[0], "minimum": policy[1], "margin": policy[2], "prefer_base_ties": policy[3]},
            "macro_f1": result["macro-f1"], "precision": result["macro-p"], "recall": result["macro-r"],
            "changes": changes,
        })
    scored.sort(key=lambda item: (-item["macro_f1"], item["changes"], -item["precision"], json.dumps(item["policy"], sort_keys=True)))

    # Strict leave-one-subject-out policy selection.  Each held row is predicted
    # with the best grid policy chosen using all other released-train subjects.
    loo_predictions = []
    loo_selected = Counter()
    for held in subjects:
        train_subjects = [s for s in subjects if s != held]
        ranked_policies = []
        for policy in policies:
            rows = predict(policy)
            rows = [r for r in rows if r["SubjectEntity"] in train_subjects]
            result = metric(rows, [r for r in gold_rows if r.get("SubjectEntity") in train_subjects])
            changes = sum(set(canonical_objects(r)) != set(base.get(r["SubjectEntity"], [])) for r in rows)
            ranked_policies.append((result["macro-f1"], -changes, result["macro-p"], policy))
        chosen = max(ranked_policies)[3]
        loo_selected[json.dumps({"ranking": chosen[0], "minimum": chosen[1], "margin": chosen[2], "prefer_base_ties": chosen[3]}, sort_keys=True)] += 1
        loo_predictions.extend(predict(chosen, only_subject=held))

    loo_path = args.output_dir / "leave_one_subject_out.predictions.jsonl"
    best_path = args.output_dir / "best_in_sample.predictions.jsonl"
    write_jsonl(loo_path, loo_predictions)
    best_tuple = (
        scored[0]["policy"]["ranking"], scored[0]["policy"]["minimum"],
        scored[0]["policy"]["margin"], scored[0]["policy"]["prefer_base_ties"],
    )
    write_jsonl(best_path, predict(best_tuple))

    row_audit = []
    for subject in subjects:
        values = []
        for value in sorted(candidates[subject], key=lambda v: (-mechanism_support[subject][v], -family_support[subject][v], v)):
            values.append({
                "value": value, "is_base": value in set(base.get(subject, [])), "is_gold": value in gold[subject],
                "mechanism_support": mechanism_support[subject][value],
                "family_support": family_support[subject][value], "view_support": view_support[subject][value],
                "families": sorted(f for f in families if value in family_values[f].get(subject, set())),
            })
        row_audit.append({"SubjectEntity": subject, "base": base.get(subject, []), "gold": sorted(gold[subject]), "values": values})
    audit_path = args.output_dir / "candidate_provenance.jsonl"
    write_jsonl(audit_path, row_audit)

    report = {
        "input_paths": len(paths), "admitted_paths": len(admitted_paths), "families": len(families),
        "mechanisms": len(mechanisms), "family_names": families,
        "mechanism_names": mechanisms, "exclusion_counts": dict(exclusion_counts),
        "candidate_values": sum(len(v) for v in candidates.values()),
        "rows_with_gold_in_pool": sum(bool(candidates[s] & gold[s]) for s in subjects),
        "base": metric(base_rows, gold_rows), "best_in_sample": scored[0],
        "leave_one_subject_out": metric(loo_predictions, gold_rows),
        "loo_selected_policies": dict(loo_selected.most_common()), "top_policies": scored[:30],
        "outputs": {"best": str(best_path), "loo": str(loo_path), "audit": str(audit_path)},
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "input_paths", "admitted_paths", "families", "mechanisms", "candidate_values",
        "rows_with_gold_in_pool", "base", "best_in_sample", "leave_one_subject_out", "loo_selected_policies",
    )}, indent=2))


if __name__ == "__main__":
    main()
