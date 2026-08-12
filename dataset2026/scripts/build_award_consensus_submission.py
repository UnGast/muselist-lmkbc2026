#!/usr/bin/env python3
"""Build a hidden/test submission from same-model Gemma award responses."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from import_responses import raw_content
from lmkbc_utils import (
    NUMERIC_RELATIONS,
    aggregate_samples,
    canonical_objects,
    normalize_string,
    parse_float,
    parse_numeric_candidates,
    parse_object_list,
    prediction_row,
    read_jsonl,
    write_jsonl,
)
from prune_award_artifacts import (
    clean_leading_the,
    clean_value,
    expand_json_object_entities,
    is_artifact,
    is_leading_the_duplicate,
    is_lowercase_name_fragment,
    is_mixed_script_artifact,
    is_model_artifact,
    is_parenthetical_duplicate_fragment,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK_DIR = ROOT / "runs" / "api_smoke" / "scads_20260626_award_consensus_test_packs"
DEFAULT_BASELINE = (
    ROOT
    / "runs"
    / "submission"
    / "submission_award_duplicate_cleanup_jsonfix_award_title_single_suffix_area_top4_capacity_nearest_cap6_area_scale_probe.jsonl"
)
DEFAULT_INPUT = ROOT / "data" / "test.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "runs" / "submission_award_consensus_build"


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["SubjectEntity"], row["Relation"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_responses(pack_dir: Path) -> list[Path]:
    return [path.with_suffix("").with_suffix(".responses.jsonl") for path in sorted(pack_dir.glob("*.pack.jsonl"))]


def import_response_file(responses: Path, output_dir: Path) -> Path:
    rows = read_jsonl(responses)
    raw_rows = []
    grouped = defaultdict(list)
    meta = {}
    for row in rows:
        raw = raw_content(row)
        parsed = row.get("parsed")
        if parsed is None:
            parsed = parse_object_list(raw)
        if row["Relation"] in NUMERIC_RELATIONS and not any(parse_float(value) is not None for value in parsed):
            parsed = parse_numeric_candidates(raw)
        raw_row = {
            "request_id": row.get("request_id"),
            "row_index": row["row_index"],
            "sample_index": row["sample_index"],
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
            "raw": raw,
            "parsed": parsed,
        }
        raw_rows.append(raw_row)
        key = (row["row_index"], row["SubjectEntity"], row["Relation"])
        grouped[key].append(parsed)
        meta[key] = {"SubjectEntity": row["SubjectEntity"], "Relation": row["Relation"]}

    predictions = []
    for key, samples in sorted(grouped.items()):
        relation = meta[key]["Relation"]
        predictions.append(prediction_row(meta[key], aggregate_samples(relation, samples, None, 1)))

    run_dir = output_dir / "imported" / responses.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "raw.jsonl", raw_rows)
    predictions_path = run_dir / "predictions.jsonl"
    write_jsonl(predictions_path, predictions)
    return predictions_path


def object_votes(paths: list[Path]) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    votes: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in paths:
        for row in read_jsonl(path):
            if row.get("Relation") != "awardWonBy":
                continue
            key = row_key(row)
            seen_in_source = set()
            for obj in canonical_objects(row):
                norm = normalize_string(obj)
                if not norm or norm in seen_in_source:
                    continue
                seen_in_source.add(norm)
                entry = votes[key].setdefault(norm, {"display": obj, "count": 0, "sources": []})
                entry["count"] += 1
                entry["sources"].append(str(path))
    return votes


def voted_objects(votes: dict[str, dict[str, Any]], min_votes: int) -> list[str]:
    kept = [
        (entry["count"], normalize_string(entry["display"]), entry["display"])
        for entry in votes.values()
        if int(entry["count"]) >= min_votes
    ]
    return [display for _, _, display in sorted(kept, key=lambda item: (-item[0], item[1]))]


def dedupe(values: list[str]) -> list[str]:
    out = []
    seen = set()
    for value in values:
        norm = normalize_string(value)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(value)
    return out


def apply_consensus(
    baseline: list[dict[str, Any]],
    votes_by_key: dict[tuple[str, str], dict[str, dict[str, Any]]],
    *,
    min_votes: int,
    cap: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = deepcopy(baseline)
    changes = []
    for row in rows:
        if row["Relation"] != "awardWonBy":
            continue
        old = canonical_objects(row)
        voted = voted_objects(votes_by_key.get(row_key(row), {}), min_votes)
        new = dedupe(voted + old)
        if cap:
            new = new[:cap]
        if new != old:
            row["ObjectEntities"] = new
            changes.append(
                {
                    "SubjectEntity": row["SubjectEntity"],
                    "old_count": len(old),
                    "new_count": len(new),
                    "old": "|".join(old),
                    "new": "|".join(new),
                }
            )
    return rows, changes


def clean_awards(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = deepcopy(rows)
    changes = []
    for row in out:
        if row["Relation"] != "awardWonBy":
            continue
        old_objects = canonical_objects(row)
        dropped = []
        kept = []
        expanded_objects = []
        for obj in old_objects:
            should_drop = (
                is_artifact(obj)
                or is_model_artifact(obj)
                or is_mixed_script_artifact(obj)
                or is_lowercase_name_fragment(obj)
                or is_leading_the_duplicate(obj, old_objects)
                or is_parenthetical_duplicate_fragment(obj, old_objects)
            )
            if should_drop:
                dropped.append(obj)
                continue
            expanded = expand_json_object_entities(obj)
            if expanded is not None:
                expanded_objects.append(obj)
                kept.extend(expanded)
                continue
            cleaned = clean_leading_the(clean_value(obj, True))
            kept.append(cleaned)

        deduped = dedupe(kept)
        if not dropped and not expanded_objects and deduped == old_objects:
            continue
        row["ObjectEntities"] = deduped
        changes.append(
            {
                "SubjectEntity": row["SubjectEntity"],
                "dropped_count": len(dropped),
                "dropped": "|".join(dropped + expanded_objects),
                "old": "|".join(old_objects),
                "new": "|".join(deduped),
            }
        )
    return out, changes


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def validate_shape(rows: list[dict[str, Any]], input_rows: list[dict[str, Any]]) -> None:
    if len(rows) != len(input_rows):
        raise SystemExit(f"Row count mismatch: predictions={len(rows)} input={len(input_rows)}")
    for index, (pred, source) in enumerate(zip(rows, input_rows, strict=True), start=1):
        if pred["SubjectEntity"] != source["SubjectEntity"] or pred["Relation"] != source["Relation"]:
            raise SystemExit(f"Row {index} key mismatch: {pred} != {source}")


def package_submission(jsonl_path: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(jsonl_path, arcname="submission.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--response", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--name", default="submission_award_consensus_gemma_v2_cap80_clean")
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--cap", type=int, default=80)
    args = parser.parse_args()

    responses = args.response or expected_responses(args.pack_dir)
    missing = [path for path in responses if not path.exists()]
    if missing:
        print("Missing response files:")
        for path in missing:
            print(f"- {path}")
        raise SystemExit(
            "Run scripts/run_openai_prompt_pack.py for each exported pack first, then rerun this builder."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    imported_predictions = [import_response_file(path, args.output_dir) for path in responses]
    baseline_rows = read_jsonl(args.baseline)
    input_rows = read_jsonl(args.input)
    validate_shape(baseline_rows, input_rows)

    consensus_rows, consensus_changes = apply_consensus(
        baseline_rows,
        object_votes(imported_predictions),
        min_votes=args.min_votes,
        cap=args.cap,
    )
    consensus_path = args.output_dir / f"{args.name}.raw_consensus.jsonl"
    write_jsonl(consensus_path, consensus_rows)
    write_tsv(
        args.output_dir / f"{args.name}.raw_consensus.changes.tsv",
        consensus_changes,
        ["SubjectEntity", "old_count", "new_count", "old", "new"],
    )

    cleaned_rows, clean_changes = clean_awards(consensus_rows)
    validate_shape(cleaned_rows, input_rows)
    submission_path = args.output_dir / f"{args.name}.jsonl"
    write_jsonl(submission_path, cleaned_rows)
    write_tsv(
        args.output_dir / f"{args.name}.artifact_clean.changes.tsv",
        clean_changes,
        ["SubjectEntity", "dropped_count", "dropped", "old", "new"],
    )
    zip_path = args.output_dir / f"{args.name}.zip"
    package_submission(submission_path, zip_path)

    report = {
        "baseline": str(args.baseline),
        "input": str(args.input),
        "responses": [str(path) for path in responses],
        "imported_predictions": [str(path) for path in imported_predictions],
        "min_votes": args.min_votes,
        "cap": args.cap,
        "raw_consensus": str(consensus_path),
        "raw_consensus_changed_rows": len(consensus_changes),
        "submission": str(submission_path),
        "artifact_clean_changed_rows": len(clean_changes),
        "zip": str(zip_path),
        "sha256": {
            "raw_consensus": sha256(consensus_path),
            "submission": sha256(submission_path),
            "zip": sha256(zip_path),
        },
    }
    report_path = args.output_dir / f"{args.name}.report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
