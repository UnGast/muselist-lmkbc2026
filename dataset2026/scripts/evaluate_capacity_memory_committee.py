#!/usr/bin/env python3
"""Evaluate leakage-safe family voting over saved capacity predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path) -> dict[str, tuple[str, ...]]:
    rows = {}
    with path.open() as fh:
        for line in fh:
            row = json.loads(line)
            if row["Relation"] != "hasCapacity":
                continue
            vals = row.get("ObjectEntities", [])
            flat = []
            for value in vals:
                if isinstance(value, list):
                    flat.extend(str(x) for x in value)
                else:
                    flat.append(str(value))
            rows[row["SubjectEntity"]] = tuple(dict.fromkeys(flat))
    return rows


def score(pred: dict[str, tuple[str, ...]], gold: dict[str, tuple[str, ...]], keys: list[str]) -> float:
    total = 0.0
    for key in keys:
        p, g = set(pred.get(key, ())), set(gold[key])
        if not p and not g:
            total += 1.0
        elif p and g:
            precision, recall = len(p & g) / len(p), len(p & g) / len(g)
            total += 2 * precision * recall / (precision + recall) if precision + recall else 0
    return total / len(keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--family", action="append", nargs=2, metavar=("NAME", "GLOB"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    gold = load(args.gold)
    base = load(args.base)
    keys = list(base)
    families: dict[str, list[dict[str, tuple[str, ...]]]] = {}
    paths: dict[str, list[str]] = {}
    for name, pattern in args.family:
        matched = sorted(Path().glob(pattern))
        if not matched:
            raise SystemExit(f"no files for {name}: {pattern}")
        families[name] = [load(path) for path in matched]
        paths[name] = [str(path) for path in matched]

    # One vote per family prevents large prompt families from dominating.
    family_votes: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    for family, members in families.items():
        for key in keys:
            counts = Counter(v for member in members for v in member.get(key, ()))
            if counts:
                top = max(counts.values())
                family_votes[family][key] = tuple(sorted(v for v, n in counts.items() if n == top))
            else:
                family_votes[family][key] = ()

    policies = {"base": base}
    for threshold in range(1, len(families) + 1):
        out = {}
        for key in keys:
            counts = Counter(v for votes in family_votes.values() for v in votes[key])
            selected = tuple(sorted(v for v, n in counts.items() if n >= threshold))
            out[key] = selected
        policies[f"family_support_{threshold}"] = out
        policies[f"base_if_supported_{threshold}"] = {
            key: tuple(v for v in base.get(key, ()) if v in set(out[key])) for key in keys
        }
        policies[f"base_else_support_{threshold}"] = {
            key: base.get(key, ()) or out[key] for key in keys
        }

    # Leave-one-subject-out reliability weighting, trained only on other released-train rows.
    weighted = {}
    for heldout in keys:
        weights = {}
        train_keys = [key for key in keys if key != heldout]
        for family, votes in family_votes.items():
            weights[family] = score(votes, gold, train_keys)
        totals = Counter()
        for family, votes in family_votes.items():
            for value in votes[heldout]:
                totals[value] += weights[family]
        weighted[heldout] = (max(totals, key=totals.get),) if totals else ()
    policies["loo_reliability_weighted_top1"] = weighted

    report = {
        "keys": len(keys),
        "families": paths,
        "scores": {name: score(pred, gold, keys) for name, pred in policies.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
