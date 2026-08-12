#!/usr/bin/env python3
"""Train-token stock-exchange prior for conservative fallback experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from lmkbc_utils import canonical_objects, evaluate_predictions, format_score_table, normalize_string, read_jsonl, write_jsonl


STOP = {
    "company",
    "corp",
    "corporation",
    "group",
    "holdings",
    "holding",
    "limited",
    "ltd",
    "inc",
    "plc",
    "sa",
    "ag",
    "nv",
    "the",
    "and",
    "international",
}


def tokens(subject: str) -> set[str]:
    parts = re.findall(r"[A-Za-z][A-Za-z0-9&.-]{2,}", subject.lower())
    out = set()
    for part in parts:
        part = part.strip(".-")
        if len(part) < 3 or part in STOP:
            continue
        out.add(part)
    return out


def row_keys(row: dict[str, Any]) -> set[str]:
    return {normalize_string(obj) for obj in canonical_objects(row) if normalize_string(obj)}


def build_priors(
    train_rows: list[dict[str, Any]],
    min_token_count: int,
    min_confidence: float,
    leave_out_index: int | None = None,
) -> dict[str, tuple[str, str, int, float]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    display: dict[str, str] = {}
    for index, row in enumerate(train_rows):
        if index == leave_out_index or row["Relation"] != "companyTradesAtStockExchange":
            continue
        objects = canonical_objects(row)
        if not objects:
            continue
        for obj in objects:
            key = normalize_string(obj)
            if not key:
                continue
            display.setdefault(key, obj)
            for token in tokens(row["SubjectEntity"]):
                counts[token][key] += 1

    priors = {}
    for token, counter in counts.items():
        total = sum(counter.values())
        key, count = counter.most_common(1)[0]
        confidence = count / total if total else 0.0
        if count >= min_token_count and confidence >= min_confidence:
            priors[token] = (key, display[key], count, confidence)
    return priors


def predict_from_priors(subject: str, priors: dict[str, tuple[str, str, int, float]], max_predictions: int) -> list[str]:
    scored = []
    for token in tokens(subject):
        if token in priors:
            key, label, count, confidence = priors[token]
            scored.append((confidence, count, token, key, label))
    scored.sort(reverse=True)
    out = []
    seen = set()
    for _, _, _, key, label in scored:
        if key in seen:
            continue
        seen.add(key)
        out.append(label)
        if len(out) >= max_predictions:
            break
    return out


def leave_one_out(train_rows: list[dict[str, Any]], min_token_count: int, min_confidence: float, max_predictions: int) -> dict[str, Any]:
    pred_rows = []
    gold_rows = []
    covered = 0
    for index, row in enumerate(train_rows):
        if row["Relation"] != "companyTradesAtStockExchange":
            continue
        priors = build_priors(train_rows, min_token_count, min_confidence, index)
        pred = predict_from_priors(row["SubjectEntity"], priors, max_predictions)
        covered += bool(pred)
        pred_rows.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "Relation": row["Relation"],
                "ObjectEntities": pred,
            }
        )
        gold_rows.append(row)
    summary = evaluate_predictions(pred_rows, gold_rows)
    return {
        "rows": len(pred_rows),
        "covered": covered,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-token-count", type=int, default=2)
    parser.add_argument("--min-confidence", type=float, default=0.8)
    parser.add_argument("--max-predictions", type=int, default=1)
    parser.add_argument("--mode", choices=["fallback_empty", "union"], default="fallback_empty")
    args = parser.parse_args()

    train_rows = read_jsonl(args.train)
    priors = build_priors(train_rows, args.min_token_count, args.min_confidence)
    loo = leave_one_out(train_rows, args.min_token_count, args.min_confidence, args.max_predictions)

    rows = deepcopy(read_jsonl(args.input))
    changes = []
    for row in rows:
        if row["Relation"] != "companyTradesAtStockExchange":
            continue
        old = canonical_objects(row)
        pred = predict_from_priors(row["SubjectEntity"], priors, args.max_predictions)
        if args.mode == "fallback_empty":
            new = old or pred
        else:
            seen = {normalize_string(obj) for obj in old}
            new = old + [obj for obj in pred if normalize_string(obj) not in seen]
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old": "|".join(old),
                    "new": "|".join(new),
                    "tokens": "|".join(sorted(tokens(row["SubjectEntity"]))),
                }
            )

    write_jsonl(args.output, rows)
    summary = None
    if args.gold.exists():
        summary = evaluate_predictions(rows, read_jsonl(args.gold))
        args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print("Validation")
        print(format_score_table(summary))

    report = {
        "settings": {
            "min_token_count": args.min_token_count,
            "min_confidence": args.min_confidence,
            "max_predictions": args.max_predictions,
            "mode": args.mode,
        },
        "priors": {
            token: {"exchange_key": key, "exchange": label, "count": count, "confidence": confidence}
            for token, (key, label, count, confidence) in sorted(priors.items())
        },
        "train_leave_one_out": loo,
        "validation_macro_f1": summary["*** All Relations ***"]["macro-f1"] if summary else None,
        "changed_rows": len(changes),
    }
    args.output.with_suffix(".report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    with args.output.with_suffix(".changes.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["SubjectEntity", "old", "new", "tokens"], delimiter="\t")
        writer.writeheader()
        writer.writerows(changes)

    print(f"Train LOO rows: {loo['rows']} covered: {loo['covered']}")
    print(format_score_table(loo["summary"]))
    print(f"Wrote {args.output}")
    print(f"Changed rows: {len(changes)}")
    print(f"SHA-256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
