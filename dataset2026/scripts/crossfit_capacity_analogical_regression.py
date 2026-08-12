#!/usr/bin/env python3
"""Cross-fit continuous capacity estimates from text and capacity-blind profiles."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from import_responses import raw_content
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, read_jsonl, write_jsonl

FIELDS = ("sport", "level", "form", "setting", "country", "era")


def stable_fold(subject: str, folds: int = 5) -> int:
    return int.from_bytes(hashlib.sha256(subject.encode()).digest()[:8], "big") % folds


def number(value: object) -> float:
    try:
        return float(str(value).replace(",", ""))
    except Exception:
        return 0.0


def parse_profile(raw: str) -> dict[str, str]:
    try:
        data = json.loads(raw)
    except Exception:
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            data = json.loads(match.group(0)) if match else {}
        except Exception:
            data = {}
    return {field: str(data.get(field) or "unknown").strip().casefold() for field in FIELDS}


def grams(text: str, mode: str) -> Counter[str]:
    clean = " " + re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip() + " "
    result: Counter[str] = Counter()
    if mode in {"word", "hybrid"}:
        words = clean.split()
        result.update(f"w:{word}" for word in words)
        result.update(f"b:{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    if mode in {"char", "hybrid"}:
        compact = re.sub(r"\s+", " ", clean)
        for size in (3, 4, 5):
            result.update(f"c:{compact[i:i + size]}" for i in range(len(compact) - size + 1))
    return result


def tfidf_matrix(subjects: list[str], mode: str) -> np.ndarray:
    docs = [grams(subject, mode) for subject in subjects]
    df = Counter(key for doc in docs for key in doc)
    vocab = {key: index for index, key in enumerate(sorted(df))}
    matrix = np.zeros((len(subjects), len(vocab)), dtype=float)
    for row, doc in enumerate(docs):
        for key, count in doc.items():
            matrix[row, vocab[key]] = (1.0 + math.log(count)) * math.log((1.0 + len(docs)) / (1.0 + df[key]))
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def profile_matrix(subjects: list[str], profiles: dict[str, dict[str, str]]) -> np.ndarray:
    categories = sorted({f"{field}={profile.get(field, 'unknown')}" for profile in profiles.values() for field in FIELDS})
    index = {value: i for i, value in enumerate(categories)}
    matrix = np.zeros((len(subjects), len(categories)), dtype=float)
    for row, subject in enumerate(subjects):
        for field in FIELDS:
            value = f"{field}={profiles.get(subject, {}).get(field, 'unknown')}"
            if value in index:
                matrix[row, index[value]] = 1.0
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def rounded(value: float, grid: int) -> str:
    result = max(grid, int(round(value / grid) * grid))
    return str(result)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gold_rows = read_jsonl(args.train)
    gold_map = {r["SubjectEntity"]: number(canonical_objects(r)[0]) for r in gold_rows
                if r.get("Relation") == "hasCapacity" and len(canonical_objects(r)) == 1}
    base_rows = [r for r in read_jsonl(args.base) if r.get("Relation") == "hasCapacity" and r["SubjectEntity"] in gold_map]
    subjects = [str(r["SubjectEntity"]) for r in base_rows]
    base = {str(r["SubjectEntity"]): [str(v) for v in canonical_objects(r)] for r in base_rows}
    profiles = {str(r["SubjectEntity"]): parse_profile(raw_content(r)) for r in read_jsonl(args.profiles)}
    y = np.log(np.asarray([gold_map[s] for s in subjects], dtype=float))
    results = []
    for text_mode in ("word", "char", "hybrid"):
        text = tfidf_matrix(subjects, text_mode)
        prof = profile_matrix(subjects, profiles)
        for profile_weight in (0.0, 0.25, 0.5, 1.0, 2.0):
            similarity = text @ text.T + profile_weight * (prof @ prof.T)
            for k in (1, 2, 3, 5, 8, 12, 20, 30):
                estimates = []
                for i, subject in enumerate(subjects):
                    allowed = [j for j, other in enumerate(subjects) if stable_fold(other) != stable_fold(subject)]
                    ranked = sorted(allowed, key=lambda j: (-similarity[i, j], subjects[j]))[:k]
                    sims = np.asarray([max(similarity[i, j], 0.0) for j in ranked])
                    logs = y[ranked]
                    estimates.append({
                        "mean": float(np.mean(logs)),
                        "median": float(np.median(logs)),
                        "weighted": float(np.average(logs, weights=sims + 0.05)),
                    })
                for aggregator in ("mean", "median", "weighted"):
                    raw = np.exp([e[aggregator] for e in estimates])
                    for grid in (1, 10, 100, 500, 1000):
                        alternate = {s: rounded(v, grid) for s, v in zip(subjects, raw, strict=True)}
                        for mode in ("alternate", "fallback_empty", "replace_all"):
                            for alpha in ((0.0,) if mode != "replace_all" else (0.0, 0.25, 0.5, 0.75)):
                                rows = []
                                for s in subjects:
                                    bv = base.get(s, [])
                                    av = alternate[s]
                                    if mode == "fallback_empty":
                                        values = bv or [av]
                                    elif mode == "alternate" or not bv or alpha == 0.0:
                                        values = [av]
                                    else:
                                        blended = math.exp(alpha * math.log(number(bv[0])) + (1 - alpha) * math.log(number(av)))
                                        values = [rounded(blended, grid)]
                                    rows.append({"SubjectEntity": s, "Relation": "hasCapacity", "ObjectEntities": values})
                                metric = evaluate_matching_predictions(rows, gold_rows)["hasCapacity"]
                                results.append({
                                    "text_mode": text_mode, "profile_weight": profile_weight, "k": k,
                                    "aggregator": aggregator, "grid": grid, "mode": mode, "alpha": alpha,
                                    "macro_f1": metric["macro-f1"], "macro_precision": metric["macro-p"],
                                    "macro_recall": metric["macro-r"], "rows": rows,
                                })
    results.sort(key=lambda r: (-r["macro_f1"], -r["macro_precision"], r["text_mode"], r["k"], r["grid"]))
    best = results[0]
    output = args.output_dir / "best.oof.predictions.jsonl"
    write_jsonl(output, best.pop("rows"))
    summary = []
    for row in results:
        row.pop("rows", None)
        summary.append(row)
    report = {"subjects": len(subjects), "best": {**best, "predictions": str(output)}, "top100": summary[:100]}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"best": report["best"], "top20": summary[:20]}, indent=2))


if __name__ == "__main__":
    main()
