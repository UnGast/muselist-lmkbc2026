#!/usr/bin/env python3
"""Diagnose train-derived numeric type priors for area and capacity."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from lmkbc_utils import (
    ROOT,
    canonical_objects,
    dedupe_preserve_order,
    evaluate_predictions,
    format_score_table,
    parse_float,
    prediction_row,
    read_jsonl,
    write_jsonl,
)


DEFAULT_BASELINE = (
    ROOT
    / "runs"
    / "api_smoke"
    / "scads_20260626_award_same_model_consensus_on_capacity_factor"
    / "award_consensus_union_new_first_v2_cap80_artifact_clean3.jsonl"
)
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_numeric_type_prior"


AREA_MARKERS = {
    "atoll",
    "bay",
    "country",
    "gulf",
    "island",
    "isle",
    "lake",
    "mount",
    "mountain",
    "peninsula",
    "river",
    "sea",
}

CAPACITY_MARKERS = {
    "arena",
    "bowl",
    "center",
    "centre",
    "coliseum",
    "estadio",
    "estádio",
    "field",
    "ground",
    "gymnasium",
    "oval",
    "park",
    "stade",
    "stadium",
}


def tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-zÀ-ÿ0-9']+", text.lower())


def object_value(row: dict[str, Any]) -> float | None:
    objects = canonical_objects(row)
    if not objects:
        return None
    value = parse_float(objects[0])
    return value if value is not None and value > 0 else None


def split_in_location(subject: str) -> tuple[str, str]:
    if " in " in subject:
        return subject.rsplit(" in ", 1)
    return subject, ""


def area_keys(subject: str) -> list[tuple[str, str]]:
    lowered = subject.lower()
    toks = tokens(lowered)
    keys: list[tuple[str, str]] = []

    marker_patterns = [
        ("lake", r"\blake\b"),
        ("island", r"\bisland\b|\bisle\b|\bîle\b|øya\b|isla\b"),
        ("river", r"\briver\b"),
        ("mountain", r"\bmount\b|\bmountain\b|\brange\b"),
        ("sea", r"\bsea\b"),
        ("bay", r"\bbay\b"),
        ("gulf", r"\bgulf\b"),
        ("peninsula", r"\bpeninsula\b"),
        ("atoll", r"\batoll\b"),
    ]
    for label, pattern in marker_patterns:
        if re.search(pattern, lowered):
            keys.append(("type", label))

    for marker in sorted(AREA_MARKERS):
        if marker in toks:
            keys.append(("token", marker))

    if len(toks) >= 2:
        keys.append(("suffix2", " ".join(toks[-2:])))
    if toks:
        keys.append(("last_token", toks[-1]))
    keys.append(("all_area", "all"))
    return dedupe_key_order(keys)


def capacity_keys(subject: str) -> list[tuple[str, str]]:
    name, location = split_in_location(subject)
    name_tokens = tokens(name)
    location_tokens = tokens(location)
    keys: list[tuple[str, str]] = []
    for n in (4, 3, 2, 1):
        if len(name_tokens) >= n:
            suffix = " ".join(name_tokens[-n:])
            if any(marker in suffix.split() for marker in CAPACITY_MARKERS):
                keys.append((f"suffix{n}", suffix))
    for marker in sorted(CAPACITY_MARKERS):
        if marker in name_tokens:
            keys.append(("type", marker))
    if location_tokens:
        keys.append(("location_last_token", location_tokens[-1]))
    keys.append(("all_capacity", "all"))
    return dedupe_key_order(keys)


def dedupe_key_order(keys: list[tuple[str, str]]) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def relation_keys(row: dict[str, Any]) -> list[tuple[str, str]]:
    if row["Relation"] == "hasArea":
        return area_keys(row["SubjectEntity"])
    if row["Relation"] == "hasCapacity":
        return capacity_keys(row["SubjectEntity"])
    return []


def format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.8g}"


def build_medians(rows: list[dict[str, Any]], relation: str, min_group_size: int, exclude_subject: str | None = None) -> dict[tuple[str, str], float]:
    values_by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        if row["Relation"] != relation or row["SubjectEntity"] == exclude_subject:
            continue
        value = object_value(row)
        if value is None:
            continue
        for key in relation_keys(row):
            values_by_key[key].append(value)
    return {
        key: statistics.median(values)
        for key, values in values_by_key.items()
        if len(values) >= min_group_size
    }


def prior_objects(row: dict[str, Any], medians: dict[tuple[str, str], float], max_preds: int) -> list[str]:
    objects: list[str] = []
    seen: set[str] = set()
    for key in relation_keys(row):
        if key not in medians:
            continue
        value = format_number(medians[key])
        if value not in seen:
            seen.add(value)
            objects.append(value)
        if len(objects) >= max_preds:
            break
    return objects


def combine(old: list[str], new: list[str], mode: str) -> list[str]:
    if mode == "prior_only":
        return new
    if mode == "fallback_empty":
        return old if old else new
    if mode == "append":
        return dedupe_preserve_order(old + new)
    if mode == "replace_single":
        return new[:1] if new else old
    raise ValueError(f"unknown mode {mode}")


def loo_report(train_rows: list[dict[str, Any]], relation: str, min_group_sizes: list[int], max_preds_values: list[int]) -> list[dict[str, Any]]:
    rows = [row for row in train_rows if row["Relation"] == relation and object_value(row) is not None]
    report = []
    for min_group_size in min_group_sizes:
        for max_preds in max_preds_values:
            preds = []
            covered = 0
            for row in rows:
                medians = build_medians(rows, relation, min_group_size, exclude_subject=row["SubjectEntity"])
                objects = prior_objects(row, medians, max_preds)
                covered += bool(objects)
                preds.append(prediction_row(row, objects))
            summary = evaluate_predictions(preds, rows)[relation]
            report.append(
                {
                    "relation": relation,
                    "min_group_size": min_group_size,
                    "max_preds": max_preds,
                    "covered": covered,
                    "macro_f1": summary["macro-f1"],
                    "macro_p": summary["macro-p"],
                    "macro_r": summary["macro-r"],
                    "avg_preds": summary["avg. #preds"],
                    "empty": summary["#empty preds"],
                }
            )
    report.sort(key=lambda row: (row["macro_f1"], row["macro_p"], row["covered"]), reverse=True)
    return report


def validation_sweep(
    baseline_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    gold_rows: list[dict[str, Any]],
    output_dir: Path,
    min_group_sizes: list[int],
    max_preds_values: list[int],
    modes: list[str],
) -> list[dict[str, Any]]:
    base_summary = evaluate_predictions(baseline_rows, gold_rows)
    base_macro = base_summary["*** All Relations ***"]["macro-f1"]
    results = []
    for relation in ["hasArea", "hasCapacity"]:
        for min_group_size in min_group_sizes:
            medians = build_medians(train_rows, relation, min_group_size)
            for max_preds in max_preds_values:
                prior_by_subject = {
                    row["SubjectEntity"]: prior_objects(row, medians, max_preds)
                    for row in baseline_rows
                    if row["Relation"] == relation
                }
                for mode in modes:
                    candidate = []
                    changes = []
                    for row in baseline_rows:
                        if row["Relation"] != relation:
                            candidate.append(row)
                            continue
                        old = canonical_objects(row)
                        new = combine(old, prior_by_subject[row["SubjectEntity"]], mode)
                        candidate.append(prediction_row(row, new))
                        if old != new:
                            changes.append({"SubjectEntity": row["SubjectEntity"], "old": old, "new": new})
                    summary = evaluate_predictions(candidate, gold_rows)
                    macro = summary["*** All Relations ***"]["macro-f1"]
                    record = {
                        "relation": relation,
                        "min_group_size": min_group_size,
                        "max_preds": max_preds,
                        "mode": mode,
                        "changed_rows": len(changes),
                        "macro_f1": macro,
                        "relation_f1": summary[relation]["macro-f1"],
                        "relation_p": summary[relation]["macro-p"],
                        "relation_r": summary[relation]["macro-r"],
                    }
                    if len(changes) and macro >= base_macro:
                        stem = f"{relation}_m{min_group_size}_k{max_preds}_{mode}"
                        out = output_dir / f"{stem}.jsonl"
                        change_path = output_dir / f"{stem}.changes.json"
                        write_jsonl(out, candidate)
                        change_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n")
                        out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
                        record.update(
                            {
                                "output": str(out),
                                "output_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                                "changes": str(change_path),
                                "changes_sha256": hashlib.sha256(change_path.read_bytes()).hexdigest(),
                            }
                        )
                    results.append(record)
    results.sort(key=lambda row: (row["macro_f1"], row["relation_f1"]), reverse=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "data" / "val.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-group-sizes", type=int, nargs="+", default=[2, 3, 4, 5, 8, 10, 15, 20])
    parser.add_argument("--max-preds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--modes", nargs="+", default=["prior_only", "fallback_empty", "append", "replace_single"])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = read_jsonl(args.train)
    baseline_rows = read_jsonl(args.baseline)
    gold_rows = read_jsonl(args.gold)
    base_summary = evaluate_predictions(baseline_rows, gold_rows)

    loo = {
        relation: loo_report(train_rows, relation, args.min_group_sizes, args.max_preds)
        for relation in ["hasArea", "hasCapacity"]
    }
    validation = validation_sweep(
        baseline_rows,
        train_rows,
        gold_rows,
        args.output_dir,
        args.min_group_sizes,
        args.max_preds,
        args.modes,
    )

    report = {
        "baseline": str(args.baseline),
        "baseline_macro_f1": base_summary["*** All Relations ***"]["macro-f1"],
        "baseline_relations": {
            rel: base_summary[rel]["macro-f1"]
            for rel in ["hasArea", "hasCapacity"]
        },
        "train": str(args.train),
        "gold": str(args.gold),
        "hypothesis": "Train-derived type-token medians may provide legal closed-book numeric priors for hard area/capacity rows.",
        "leave_one_out": loo,
        "validation": validation,
    }
    report_path = args.output_dir / "numeric_type_prior_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print("Baseline")
    print(format_score_table(base_summary))
    print("Leave-one-out best")
    for relation in ["hasArea", "hasCapacity"]:
        best = loo[relation][0]
        print(
            f"{relation} m={best['min_group_size']} k={best['max_preds']} "
            f"f1={best['macro_f1']:.6f} p={best['macro_p']:.6f} r={best['macro_r']:.6f} covered={best['covered']}"
        )
    print("Validation top 20")
    for row in validation[:20]:
        print(
            f"{row['macro_f1']:.10f} {row['relation_f1']:.10f} changed={row['changed_rows']:3d} "
            f"{row['relation']} m={row['min_group_size']} k={row['max_preds']} {row['mode']}"
        )
    print(f"Wrote {report_path}")
    print(f"SHA-256: {hashlib.sha256(report_path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
