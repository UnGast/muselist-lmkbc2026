#!/usr/bin/env python3
"""Apply a frozen candidate-constrained capacity analogy policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from crossfit_capacity_analogical_regression import parse_profile
from import_responses import raw_content
from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl

FIELDS = ("sport", "level", "form", "setting", "country", "era")


def fold(subject: str, n: int = 5) -> int:
    return int.from_bytes(hashlib.sha256(subject.encode()).digest()[:8], "big") % n


def number(value: object) -> float:
    try:
        return float(str(value).replace(",", ""))
    except Exception:
        return 0.0


def norm(value: object) -> str:
    x = number(value)
    return format(x, ".12g") if x else ""


def grams(text: str) -> Counter[str]:
    clean = " " + re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip() + " "
    out: Counter[str] = Counter()
    compact = re.sub(r"\s+", " ", clean)
    for size in (3, 4, 5):
        out.update(f"c:{compact[i:i + size]}" for i in range(len(compact) - size + 1))
    return out


def tfidf(train: list[str], target: list[str]) -> tuple[np.ndarray, np.ndarray]:
    train_docs = [grams(s) for s in train]
    target_docs = [grams(s) for s in target]
    df = Counter(key for doc in train_docs for key in doc)
    vocab = {key: i for i, key in enumerate(sorted(df))}
    def matrix(docs: list[Counter[str]]) -> np.ndarray:
        result = np.zeros((len(docs), len(vocab)))
        for row, doc in enumerate(docs):
            for key, count in doc.items():
                if key in vocab:
                    result[row, vocab[key]] = (1 + math.log(count)) * math.log((1 + len(train_docs)) / (1 + df[key]))
        return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
    return matrix(train_docs), matrix(target_docs)


def profile_vectors(train: list[str], target: list[str], profiles: dict[str, dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    categories = sorted({f"{field}={profiles.get(s, {}).get(field, 'unknown')}" for s in train for field in FIELDS})
    index = {v: i for i, v in enumerate(categories)}
    def matrix(subjects: list[str]) -> np.ndarray:
        result = np.zeros((len(subjects), len(categories)))
        for row, subject in enumerate(subjects):
            for field in FIELDS:
                key = f"{field}={profiles.get(subject, {}).get(field, 'unknown')}"
                if key in index:
                    result[row, index[key]] = 1
        return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
    return matrix(train), matrix(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-gold", type=Path, required=True)
    parser.add_argument("--train-base", type=Path, required=True,
                        help="Defines the exact released-train calibration universe")
    parser.add_argument("--train-profiles", type=Path, required=True)
    parser.add_argument("--target-input", type=Path, required=True)
    parser.add_argument("--target-base", type=Path, required=True)
    parser.add_argument("--target-candidate-audit", type=Path, required=True)
    parser.add_argument("--target-profiles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-weight", type=float, default=0.25)
    parser.add_argument("--bandwidth", type=float, default=0.01)
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--source-bonus", type=float, default=0.03)
    parser.add_argument("--min-evidence", type=float, default=0.4)
    parser.add_argument("--margin", type=float, default=0.2)
    args = parser.parse_args()

    train_keys = {
        r["SubjectEntity"] for r in read_jsonl(args.train_base) if r.get("Relation") == "hasCapacity"
    }
    train_gold_rows = [
        r for r in read_jsonl(args.train_gold)
        if r.get("Relation") == "hasCapacity" and r.get("SubjectEntity") in train_keys
    ]
    train_subjects = [r["SubjectEntity"] for r in train_gold_rows]
    train_values = np.asarray([math.log(number(canonical_objects(r)[0])) for r in train_gold_rows])
    target_rows = [r for r in read_jsonl(args.target_input) if r.get("Relation") == "hasCapacity"]
    target_subjects = [r["SubjectEntity"] for r in target_rows]
    target_set = set(target_subjects)
    base = {
        r["SubjectEntity"]: [norm(v) for v in canonical_objects(r) if number(v)]
        for r in read_jsonl(args.target_base) if r.get("Relation") == "hasCapacity" and r.get("SubjectEntity") in target_set
    }
    audit = {r["SubjectEntity"]: r for r in read_jsonl(args.target_candidate_audit)}
    candidates = {
        s: sorted({norm(v["value"]) for v in audit[s]["values"] if number(v["value"])} | set(base.get(s, [])), key=number)
        for s in target_subjects
    }
    provenance = {s: {norm(v["value"]): v for v in audit[s]["values"] if number(v["value"])} for s in target_subjects}
    profiles = {}
    for path in (args.train_profiles, args.target_profiles):
        profiles.update({r["SubjectEntity"]: parse_profile(raw_content(r)) for r in read_jsonl(path)})
    train_text, target_text = tfidf(train_subjects, target_subjects)
    train_prof, target_prof = profile_vectors(train_subjects, target_subjects, profiles)
    similarity = target_text @ train_text.T + args.profile_weight * (target_prof @ train_prof.T)

    predictions = []
    audit_rows = []
    for i, subject in enumerate(target_subjects):
        allowed = [j for j, train_subject in enumerate(train_subjects) if fold(train_subject) != fold(subject)]
        allowed.sort(key=lambda j: (-similarity[i, j], train_subjects[j]))
        allowed = allowed[:args.neighbors]
        scores = {}
        for value in candidates[subject]:
            lv = math.log(number(value))
            evidence = float(sum(
                max(similarity[i, j], 0.0) * math.exp(-0.5 * ((lv - train_values[j]) / args.bandwidth) ** 2)
                for j in allowed
            ))
            mechanism_support = provenance[subject].get(value, {}).get("mechanism_support", 0)
            scores[value] = evidence + args.source_bonus * math.log1p(mechanism_support)
        ranked = sorted(candidates[subject], key=lambda v: (scores[v], provenance[subject].get(v, {}).get("mechanism_support", 0), -number(v)), reverse=True)
        choice = ranked[0] if ranked else None
        base_score = max((scores.get(v, 0.0) for v in base.get(subject, [])), default=0.0)
        choice_score = scores.get(choice, 0.0)
        change = choice is not None and choice not in set(base.get(subject, [])) and choice_score >= args.min_evidence and choice_score - base_score >= args.margin
        values = [choice] if change else base.get(subject, [])
        predictions.append({"SubjectEntity": subject, "Relation": "hasCapacity", "ObjectEntities": values})
        audit_rows.append({"SubjectEntity": subject, "base": base.get(subject, []), "chosen": values, "changed": change,
                           "choice_score": choice_score, "base_score": base_score,
                           "ranked": [{"value": v, "score": scores[v]} for v in ranked[:10]],
                           "neighbors": [{"subject": train_subjects[j], "similarity": similarity[i, j], "gold": math.exp(train_values[j])} for j in allowed]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, predictions)
    write_jsonl(args.output.with_suffix(".audit.jsonl"), audit_rows)
    manifest = {"policy": {"text_mode": "char", "profile_weight": args.profile_weight, "bandwidth": args.bandwidth,
                           "neighbors": args.neighbors, "source_bonus": args.source_bonus, "min_evidence": args.min_evidence,
                           "margin": args.margin, "folds": 5}, "train_rows": len(train_subjects), "target_rows": len(target_subjects),
                "changed_rows": sum(r["changed"] for r in audit_rows), "output": str(args.output)}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
