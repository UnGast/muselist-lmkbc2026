#!/usr/bin/env python3
"""Apply frozen edition-consensus AND reverse-title-consensus award additions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from apply_award_source_semantic_roundtrip import same_identity
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, normalize_string, read_jsonl, write_jsonl


def payload(raw: str) -> dict:
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        match = re.search(r"\{.*\}", raw or "", re.S)
        try:
            value = json.loads(match.group()) if match else {}
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}


def edition_accepts(rows: list[dict]) -> tuple[bool, str]:
    editions = []
    for row in rows:
        value = payload(row.get("raw", ""))
        if value.get("received") is not True:
            continue
        match = re.search(r"(?:19|20)\d{2}(?:[-/]\d{2,4})?", str(value.get("edition") or "").casefold())
        if match:
            editions.append(match.group())
    winner, support = Counter(editions).most_common(1)[0] if editions else ("", 0)
    return support >= 2, winner


def reverse_accepts(rows: list[dict], award: str) -> tuple[bool, int]:
    support = sum(normalize_string(str(payload(row.get("raw", "")).get("Choice") or "")) == normalize_string(award) for row in rows)
    return support >= 2, support


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--edition-responses", type=Path, required=True)
    parser.add_argument("--reverse-responses", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gold", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    edition, reverse = defaultdict(list), defaultdict(list)
    for row in read_jsonl(args.edition_responses):
        edition[(row["SubjectEntity"], normalize_string(row["candidate"]))].append(row)
    for row in read_jsonl(args.reverse_responses):
        reverse[(row["SubjectEntity"], normalize_string(row["candidate"]))].append(row)
    base_rows = [row for row in read_jsonl(args.base) if row.get("Relation") == "awardWonBy"]
    values = {row["SubjectEntity"]: list(canonical_objects(row)) for row in base_rows}
    audit, accepted = [], []
    for key in sorted(set(edition) | set(reverse)):
        award, _ = key
        rows = edition.get(key) or reverse.get(key)
        candidate = str(rows[0]["candidate"])
        edition_ok, edition_value = edition_accepts(edition.get(key, []))
        reverse_ok, reverse_support = reverse_accepts(reverse.get(key, []), award)
        identity_duplicate = any(same_identity(candidate, existing) for existing in values.get(award, []))
        keep = edition_ok and reverse_ok and not identity_duplicate
        audit.append({"SubjectEntity": award, "candidate": candidate, "edition_ok": edition_ok, "edition": edition_value, "reverse_ok": reverse_ok, "reverse_support": reverse_support, "identity_duplicate": identity_duplicate, "accepted": keep})
        if keep:
            values[award].append(candidate)
            accepted.append({"SubjectEntity": award, "candidate": candidate, "edition": edition_value, "reverse_support": reverse_support})
    output = [{"SubjectEntity": row["SubjectEntity"], "Relation": "awardWonBy", "ObjectEntities": values[row["SubjectEntity"]]} for row in base_rows]
    prediction_path = args.output_dir / "predictions.jsonl"
    write_jsonl(prediction_path, output); write_jsonl(args.output_dir / "audit.jsonl", audit); write_jsonl(args.output_dir / "accepted.jsonl", accepted)
    report = {"edition_responses_sha256": hashlib.sha256(args.edition_responses.read_bytes()).hexdigest(), "reverse_responses_sha256": hashlib.sha256(args.reverse_responses.read_bytes()).hexdigest(), "accepted": len(accepted), "prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest()}
    if args.gold:
        gold = read_jsonl(args.gold); report["base_score"] = evaluate_matching_predictions(base_rows, gold)["awardWonBy"]; report["selected_score"] = evaluate_matching_predictions(output, gold)["awardWonBy"]
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
