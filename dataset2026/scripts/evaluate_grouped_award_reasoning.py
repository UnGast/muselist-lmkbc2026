#!/usr/bin/env python3
"""Evaluate award recipients recovered from repeated, saved Muse reasoning traces.

Unlike ``evaluate_award_reasoning_rolls.py``, support here is counted across
independent response frames. Repeating a name many times in one trace therefore
cannot manufacture consensus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_award_reasoning_rolls import clean_candidate, union
from import_responses_final_json import final_answer_segment, raw_content
from lmkbc_utils import (
    evaluate_matching_predictions,
    normalize_string,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


# Muse alternates between ``1901 Name`` and ``1901 – Name`` in otherwise
# identical chronological reconstructions. The older salvage experiment only
# recognized the latter.
YEAR_PREFIX = re.compile(
    r"^\s*(?:[-*]\s*)?(?:19|20)\d{2}(?:\s*[-–/]\s*\d{2,4})?\s*(?::|–|—|-)?\s+(.+?)\s*$"
)


def recovered_candidates(reasoning: str) -> list[str]:
    result = []
    for line in reasoning.splitlines():
        match = YEAR_PREFIX.match(line)
        if not match:
            continue
        for part in re.split(r"\s*[,;]\s*", match.group(1)):
            candidate = clean_candidate(part)
            if candidate:
                result.append(candidate)
    return result


def metric(rows: list[dict], gold: list[dict]) -> dict:
    value = evaluate_matching_predictions(rows, gold)["awardWonBy"]
    return {
        "macro_f1": value["macro-f1"],
        "macro_precision": value["macro-p"],
        "macro_recall": value["macro-r"],
        "avg_predictions": value["avg. #preds"],
        "empty_predictions": value["#empty preds"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(args.responses):
        if row.get("Relation") == "awardWonBy":
            grouped[str(row["SubjectEntity"])].append(row)
    gold = read_jsonl(args.gold)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    policy_rows: dict[str, list[dict]] = defaultdict(list)
    audit = []
    for subject, frames in grouped.items():
        final_support: Counter[str] = Counter()
        reasoning_support: Counter[str] = Counter()
        surfaces: dict[str, str] = {}
        per_frame = []
        for frame in frames:
            finals = parse_object_list(final_answer_segment(raw_content(frame)))
            recovered = recovered_candidates(str(frame.get("reasoning") or ""))
            final_keys = {normalize_string(value) for value in finals if normalize_string(value)}
            reasoning_keys = {normalize_string(value) for value in recovered if normalize_string(value)}
            final_support.update(final_keys)
            reasoning_support.update(reasoning_keys)
            for value in finals + recovered:
                surfaces.setdefault(normalize_string(value), value)
            per_frame.append({
                "sample_index": frame.get("sample_index"),
                "final_unique": len(final_keys),
                "reasoning_unique": len(reasoning_keys),
            })

        def select(counter: Counter[str], threshold: int) -> list[str]:
            return [surfaces[key] for key, count in counter.most_common() if key and count >= threshold]

        final2 = select(final_support, 2)
        base = {"SubjectEntity": subject, "Relation": "awardWonBy"}
        policy_rows["current_final_min2"].append({**base, "ObjectEntities": final2})
        for threshold in range(1, 5):
            reasoning = select(reasoning_support, threshold)
            policy_rows[f"reasoning_frame_min{threshold}"].append({**base, "ObjectEntities": reasoning})
            policy_rows[f"union_final2_reasoning_frame_min{threshold}"].append(
                {**base, "ObjectEntities": union(final2, reasoning)}
            )
        audit.append({
            "SubjectEntity": subject,
            "frames": len(frames),
            "final_support_histogram": dict(Counter(final_support.values())),
            "reasoning_support_histogram": dict(Counter(reasoning_support.values())),
            "per_frame": per_frame,
        })

    report_policies = {}
    for name, rows in sorted(policy_rows.items()):
        output = args.output_dir / f"{name}.predictions.jsonl"
        write_jsonl(output, rows)
        report_policies[name] = {
            **metric(rows, gold),
            "predictions": str(output),
            "predictions_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        }

    candidates = [name for name in report_policies if name.startswith("union_")]
    fold_choices = []
    stitched = []
    subjects = sorted(grouped)
    for held_out in subjects:
        training_subjects = set(subjects) - {held_out}
        ranked = []
        for name in candidates:
            training_rows = [row for row in policy_rows[name] if row["SubjectEntity"] in training_subjects]
            score = metric(training_rows, gold)
            ranked.append((score["macro_f1"], score["macro_precision"], -score["avg_predictions"], name))
        chosen = max(ranked)[-1]
        held_row = next(row for row in policy_rows[chosen] if row["SubjectEntity"] == held_out)
        stitched.append(held_row)
        fold_choices.append({"held_out": held_out, "chosen_policy": chosen})

    audit_path = args.output_dir / "grouped_reasoning_audit.jsonl"
    write_jsonl(audit_path, audit)
    stitched_path = args.output_dir / "leave_one_award_out.predictions.jsonl"
    write_jsonl(stitched_path, stitched)
    report = {
        "purpose": "Train-only distinct-frame consensus over year-anchored names in saved reasoning from the active four-frame award prompt.",
        "responses": str(args.responses),
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "subjects": len(subjects),
        "frames": sum(len(rows) for rows in grouped.values()),
        "policies": report_policies,
        "leave_one_award_out": {
            "fold_choices": fold_choices,
            "metrics": metric(stitched, gold),
            "predictions": str(stitched_path),
            "predictions_sha256": hashlib.sha256(stitched_path.read_bytes()).hexdigest(),
        },
        "audit": str(audit_path),
    }
    report_path = args.output_dir / "grouped_award_reasoning_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"report": str(report_path), **report}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
