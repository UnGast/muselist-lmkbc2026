#!/usr/bin/env python3
"""Apply exact source-semantic acceptance with cross-provider support."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from apply_award_source_semantic_roundtrip import issuer_source_qualifies, parse_record, same_identity
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl


def qualifies(row: dict) -> bool:
    record = parse_record(row.get("raw", ""))
    candidate = str(row.get("candidate", "")).strip()
    return bool(
        record
        and record.get("verified") is True
        and normalize_string(candidate) == normalize_string(str(record.get("reverse_recipient") or ""))
        and issuer_source_qualifies(row["SubjectEntity"], record.get("edition"), record.get("source_key"))
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, action="append", required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--minimum-support", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    evidence: dict[tuple[str, str], dict] = defaultdict(lambda: {"providers": set()})
    for provider_index, path in enumerate(args.responses):
        for row in read_jsonl(path):
            if not qualifies(row):
                continue
            key = (row["SubjectEntity"], normalize_string(str(row["candidate"])))
            evidence[key].update({"SubjectEntity": row["SubjectEntity"], "candidate": row["candidate"]})
            evidence[key]["providers"].add(provider_index)

    base_rows = [row for row in read_jsonl(args.base) if row.get("Relation") == "awardWonBy"]
    values = {row["SubjectEntity"]: list(canonical_objects(row)) for row in base_rows}
    accepted = []
    for item in sorted(evidence.values(), key=lambda x: (x["SubjectEntity"], normalize_string(x["candidate"]))):
        if len(item["providers"]) < args.minimum_support:
            continue
        if any(same_identity(item["candidate"], existing) for existing in values[item["SubjectEntity"]]):
            continue
        values[item["SubjectEntity"]].append(item["candidate"])
        accepted.append({"SubjectEntity": item["SubjectEntity"], "candidate": item["candidate"], "support": len(item["providers"])})

    output = [{"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy", "ObjectEntities": values[row["SubjectEntity"]]} for row in base_rows]
    prediction_path = args.output_dir / "predictions.jsonl"
    write_jsonl(prediction_path, output)
    write_jsonl(args.output_dir / "accepted.jsonl", accepted)
    report = {
        "minimum_support": args.minimum_support,
        "provider_response_sha256s": [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.responses],
        "accepted": len(accepted),
        "prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
    }
    if args.gold:
        gold_rows = read_jsonl(args.gold)
        report["base_score"] = evaluate_matching_predictions(base_rows, gold_rows)["awardWonBy"]
        report["selected_score"] = evaluate_matching_predictions(output, gold_rows)["awardWonBy"]
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
