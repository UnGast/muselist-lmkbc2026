#!/usr/bin/env python3
"""Train-derived award recipient-list length caps.

This diagnostic learns simple award-title surface buckets from released train
gold recipient counts, then applies fixed caps to validation predictions. It
does not use validation labels to choose caps; validation labels are used only
to score the frozen train-derived policy and full-validation probes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl


RELATION = "awardWonBy"


BUCKET_PATTERNS = [
    ("honorary_degree", re.compile(r"honou?rary|doctor(?:ate)?|degree", re.I)),
    ("fellowship_membership", re.compile(r"fellow|member|academy|society|association|institute", re.I)),
    ("order_medal_cross", re.compile(r"order|medal|cross|decoration|star", re.I)),
    ("peace_human_rights", re.compile(r"peace|human rights|freedom", re.I)),
    ("literary_book", re.compile(r"book|novel|literary|literature|poetry|fiction|writer", re.I)),
    ("music_film_arts", re.compile(r"film|cinema|music|album|song|theatre|theater|art|artist", re.I)),
    ("science_research", re.compile(r"science|research|physics|chemistry|mathematics|medicine|biology|engineering", re.I)),
    ("sports", re.compile(r"sport|football|basketball|baseball|hockey|olympic", re.I)),
    ("prize_award", re.compile(r"prize|award", re.I)),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def canonical_objects(row: dict[str, Any]) -> list[str]:
    return [str(obj[0] if isinstance(obj, list) and obj else obj) for obj in row.get("ObjectEntities", [])]


def bucket(subject: str) -> str:
    for name, pattern in BUCKET_PATTERNS:
        if pattern.search(subject):
            return name
    return "other"


def percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[index]


def build_train_caps(train_rows: list[dict[str, Any]], quantiles: list[float], min_bucket_size: int) -> list[dict[str, Any]]:
    counts_by_bucket: dict[str, list[int]] = {}
    all_counts = []
    for row in train_rows:
        if row["Relation"] != RELATION:
            continue
        count = len(canonical_objects(row))
        counts_by_bucket.setdefault(bucket(row["SubjectEntity"]), []).append(count)
        all_counts.append(count)
    default_caps = {f"q{q:g}": percentile(all_counts, q) for q in quantiles}
    policies = []
    for q in quantiles:
        caps = {"other": default_caps[f"q{q:g}"]}
        for name, counts in counts_by_bucket.items():
            if len(counts) >= min_bucket_size:
                caps[name] = percentile(counts, q)
        policies.append(
            {
                "name": f"train_bucket_q{str(q).replace('.', 'p')}_min{min_bucket_size}",
                "quantile": q,
                "min_bucket_size": min_bucket_size,
                "caps": caps,
                "bucket_counts": {name: len(values) for name, values in sorted(counts_by_bucket.items())},
                "bucket_train_lengths": {name: sorted(values) for name, values in sorted(counts_by_bucket.items())},
            }
        )
    return policies


def apply_caps(rows0: list[dict[str, Any]], caps: dict[str, int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = copy.deepcopy(rows0)
    changes = []
    for row in rows:
        if row["Relation"] != RELATION:
            continue
        objects = list(row.get("ObjectEntities", []))
        cap = caps.get(bucket(row["SubjectEntity"]), caps.get("other", len(objects)))
        if cap < 0:
            cap = 0
        if len(objects) <= cap:
            continue
        row["ObjectEntities"] = objects[:cap]
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "bucket": bucket(row["SubjectEntity"]),
                "cap": cap,
                "old_count": len(objects),
                "new_count": len(row["ObjectEntities"]),
                "dropped": [str(obj) for obj in objects[cap:]],
            }
        )
    return rows, changes


def score(rows: list[dict[str, Any]], gold: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return evaluate_matching_predictions(rows, gold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gold", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quantiles", type=float, nargs="*", default=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--min-bucket-sizes", type=int, nargs="*", default=[1, 2, 3, 5])
    parser.add_argument("--write-top", type=int, default=8)
    args = parser.parse_args()

    rows = read_jsonl(args.predictions)
    gold = read_jsonl(args.gold)
    train = read_jsonl(args.train)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_summary = score(rows, gold)
    baseline_macro = baseline_summary["*** All Relations ***"]["macro-f1"]
    results = []
    for min_bucket_size in args.min_bucket_sizes:
        for policy in build_train_caps(train, args.quantiles, min_bucket_size):
            candidate, changes = apply_caps(rows, policy["caps"])
            summary = score(candidate, gold)
            result = {
                **policy,
                "changed_rows": len(changes),
                "dropped_values": sum(len(change["dropped"]) for change in changes),
                "macro_f1": summary["*** All Relations ***"]["macro-f1"],
                "award_f1": summary[RELATION]["macro-f1"],
                "delta_macro_f1": summary["*** All Relations ***"]["macro-f1"] - baseline_macro,
                "sample_changes": changes[:10],
            }
            results.append((result, candidate, summary, changes))

    results.sort(key=lambda item: (item[0]["macro_f1"], item[0]["award_f1"]), reverse=True)
    for index, (result, candidate, summary, changes) in enumerate(results[: args.write_top], start=1):
        stem = f"rank{index}_{result['name']}"
        pred_path = args.output_dir / f"{stem}.jsonl"
        summary_path = args.output_dir / f"{stem}.summary.json"
        changes_path = args.output_dir / f"{stem}.changes.json"
        write_jsonl(pred_path, candidate)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        changes_path.write_text(json.dumps(changes, indent=2, ensure_ascii=False) + "\n")
        result.update(
            {
                "output": str(pred_path),
                "output_sha256": sha256(pred_path),
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
                "changes": str(changes_path),
                "changes_sha256": sha256(changes_path),
            }
        )

    report = {
        "predictions": str(args.predictions),
        "predictions_sha256": sha256(args.predictions),
        "gold": str(args.gold),
        "train": str(args.train),
        "baseline_summary": baseline_summary,
        "runs": [result for result, _, __, ___ in results],
    }
    report_path = args.output_dir / "train_award_length_cap_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(report_path),
                "sha256": sha256(report_path),
                "baseline_macro_f1": baseline_macro,
                "best": report["runs"][:5],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
