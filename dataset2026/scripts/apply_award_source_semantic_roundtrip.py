#!/usr/bin/env python3
"""Apply the frozen issuer-source semantic acceptance policy."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path

from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl


def same_identity(left: str, right: str) -> bool:
    a, b = normalize_string(left).split(), normalize_string(right).split()
    if not a or not b:
        return False
    if a == b:
        return True
    sa, sb = set(a), set(b)
    if (sa <= sb or sb <= sa) and (a[0] == b[0] or a[-1] == b[-1]):
        return True
    if a[-1] == b[-1] and a[0][0] == b[0][0]:
        if a[0] == b[0] or len(a) == len(b):
            return True
        return difflib.SequenceMatcher(None, " ".join(a), " ".join(b)).ratio() >= 0.9
    return False


def parse_record(raw: str) -> dict | None:
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def issuer_source_qualifies(subject: str, edition: object, source_key: object) -> bool:
    key = normalize_string(str(source_key or ""))
    edition_norm = normalize_string(str(edition or ""))
    subject_norm = normalize_string(subject)
    if not key or not edition_norm:
        return False
    if {"wikipedia", "table", "list"} & set(key.split()):
        return False
    stop = {"the", "of", "in", "or", "and", "award", "prize", "medal", "year"}
    title_tokens = set(subject_norm.split()) - stop
    if len(title_tokens & set(key.split())) < 2:
        return False
    return any(token in key.split() for token in edition_norm.split() if len(token) >= 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    base_rows = [row for row in read_jsonl(args.base) if row.get("Relation") == "awardWonBy"]
    values = {row["SubjectEntity"]: list(canonical_objects(row)) for row in base_rows}
    accepted, rejected = [], []
    for row in read_jsonl(args.responses):
        record = parse_record(row.get("raw", ""))
        candidate = str(row.get("candidate", "")).strip()
        reason = None
        if not record or record.get("verified") is not True:
            reason = "not_verified"
        elif normalize_string(candidate) != normalize_string(str(record.get("reverse_recipient") or "")):
            reason = "reverse_mismatch"
        elif not issuer_source_qualifies(row["SubjectEntity"], record.get("edition"), record.get("source_key")):
            reason = "source_semantic_gate"
        elif any(same_identity(candidate, existing) for existing in values.get(row["SubjectEntity"], [])):
            reason = "existing_identity"
        if reason:
            rejected.append({"request_id": row.get("request_id"), "candidate": candidate, "reason": reason})
            continue
        values[row["SubjectEntity"]].append(candidate)
        accepted.append({
            "request_id": row.get("request_id"), "SubjectEntity": row["SubjectEntity"], "candidate": candidate,
            "edition": record.get("edition"), "source_key": record.get("source_key"),
        })

    output = [{"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy", "ObjectEntities": values[row["SubjectEntity"]]} for row in base_rows]
    prediction_path = args.output_dir / "predictions.jsonl"
    write_jsonl(prediction_path, output)
    write_jsonl(args.output_dir / "accepted.jsonl", accepted)
    write_jsonl(args.output_dir / "rejected.jsonl", rejected)
    report = {
        "responses_sha256": hashlib.sha256(args.responses.read_bytes()).hexdigest(),
        "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "accepted": len(accepted),
        "rejected": len(rejected),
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
