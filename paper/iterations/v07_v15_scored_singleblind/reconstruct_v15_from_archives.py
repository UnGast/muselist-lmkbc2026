#!/usr/bin/env python3
"""Reconstruct the complete v9--v15 lineage from v8 and archived responses.

This program deliberately imports the original project parsers.  It writes every
intermediate complete-system checkpoint, checks its frozen SHA-256 identity, and
fails closed on missing/duplicate response coverage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "dataset2026"
SCRIPTS = DATA / "scripts"
sys.path.insert(0, str(SCRIPTS))

from apply_award_wikipedia_list_article_policy import parse_slug  # noqa: E402
from evaluate_muse_assistant_prefill_award import parse as parse_award_ledger  # noqa: E402
from import_muse_award_wikipedia_list import BAD, YEAR, clean as clean_wikilist  # noqa: E402
from import_responses import raw_content  # noqa: E402
from lmkbc_utils import (  # noqa: E402
    aggregate_samples,
    canonical_objects,
    evaluate_predictions,
    normalize_string,
    parse_object_list,
    read_jsonl,
    write_jsonl,
)


EXPECTED = {
    "v9_validation": "e6c57f15a7434cdb7b429e539bc1996119959c3364b84875c0c6ad97dda1b4f4",
    "v9_test": "2ee55ae1b71f3ea34a3ba3a377085fe2f0d579ab3b1895c22fee81d418aac7a2",
    "v11_validation": "7183a8a27779f952a9a972d30015a31765497bed2dc1a9ce47dc79884038bba4",
    "v11_test": "175f2c420d565f22f92c89cb12b5490dffe79b76a29f831d3923700df6d474d4",
    "v12_validation": "1100cd858bf1682e6bbe42ebbefde4cec7a66114bad929ea6369c38f22b7d9de",
    "v12_test": "e7e3913fbba552582bf7767327f3368e2cd4fc39f197f7f479bdd12ccea97a95",
    "v13_validation": "f3be4592725abd8c5169cfa75d17f230d3390bc577911412f3e2be801640c602",
    "v13_test": "8422dbdb22b10a2acaa9f4776f000236e4345d5f89d05a2d62acbd11130d2bad",
    "v15_validation": "24154b08a29a93c9e2a25fcffa67f52b73878d59bff2963a64e6bd5a1141eff5",
    "v15_test": "c03c2fb6063471174e43e378f8b6ea58b66ff9d2b799313977589718749c6182",
}

RESPONSES = {
    "stock_validation": DATA / "runs/api_smoke/openrouter_muse_stock_ticker_prefix_validation_transfer_20260811/ticker_prefix.merged.responses.jsonl",
    "stock_test": DATA / "runs/api_smoke/openrouter_muse_stock_ticker_prefix_test_20260811/ticker_prefix.merged.responses.jsonl",
    "v11_validation": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_residual_validation_20260812/residual.responses.jsonl",
    "v11_test": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_residual_test_20260812/residual.responses.jsonl",
    "v12_validation": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_residual_round2_validation_20260812/residual.responses.jsonl",
    "v12_test": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_residual_round2_test_20260812/residual.responses.jsonl",
    "v13_validation": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_minimal_validation_20260812/prefill.responses.jsonl",
    "v13_test": DATA / "runs/api_smoke/openrouter_muse_assistant_prefill_award_minimal_test_20260812/prefill.responses.jsonl",
    "v15_slug_validation": DATA / "runs/api_smoke/openrouter_muse_award_wikipedia_list_validation_20260812/slugs.responses.jsonl",
    "v15_slug_test": DATA / "runs/api_smoke/openrouter_muse_award_wikipedia_list_test_20260812/slugs.responses.jsonl",
    "v15_ledger_validation": DATA / "runs/api_smoke/openrouter_muse_award_wikipedia_list_validation_20260812/ledger.responses.jsonl",
    "v15_ledger_test": DATA / "runs/api_smoke/openrouter_muse_award_wikipedia_list_test_20260812/ledger.responses.jsonl",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_hash(path: Path, identity: str) -> None:
    actual = sha256(path)
    expected = EXPECTED[identity]
    if actual != expected:
        raise RuntimeError(f"{identity}: expected {expected}, got {actual} ({path})")


def keyed_unique(rows: list[dict], relation: str | None = None) -> dict[tuple[str, str], dict]:
    selected = {}
    for row in rows:
        if relation is not None and row.get("Relation") != relation:
            continue
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        if key in selected:
            raise RuntimeError(f"Duplicate row: {key}")
        selected[key] = row
    return selected


def union_values(base: list[str], alternate: list[str]) -> list[str]:
    output = list(base)
    seen = {normalize_string(value) for value in output}
    for value in alternate:
        key = normalize_string(value)
        if key and key not in seen:
            seen.add(key)
            output.append(value)
    return output


def replace_component(base: list[dict], replacement: dict[tuple[str, str], list[str]], relation: str) -> list[dict]:
    targets = {(str(row["SubjectEntity"]), relation) for row in base if row.get("Relation") == relation}
    if set(replacement) != targets:
        raise RuntimeError(
            f"{relation} coverage mismatch: expected {len(targets)}, found {len(replacement)}; "
            f"missing={sorted(targets - set(replacement))[:3]} extra={sorted(set(replacement) - targets)[:3]}"
        )
    return [
        {
            "SubjectEntity": row["SubjectEntity"],
            "Relation": row["Relation"],
            "ObjectEntities": replacement[(str(row["SubjectEntity"]), relation)],
        }
        if row.get("Relation") == relation
        else row
        for row in base
    ]


def apply_stock(base: list[dict], path: Path) -> list[dict]:
    replacement = {}
    for row in read_jsonl(path):
        key = (str(row["SubjectEntity"]), str(row["Relation"]))
        if key in replacement:
            raise RuntimeError(f"Duplicate stock response: {key}")
        parsed = row.get("parsed")
        replacement[key] = [str(v) for v in (parsed if parsed is not None else parse_object_list(raw_content(row)))]
    return replace_component(base, replacement, "companyTradesAtStockExchange")


def apply_residual(base: list[dict], path: Path) -> list[dict]:
    residual = {}
    for row in read_jsonl(path):
        key = (str(row["SubjectEntity"]), "awardWonBy")
        if key in residual:
            raise RuntimeError(f"Duplicate residual response: {key}")
        residual[key] = parse_award_ledger(row)
    targets = {(str(row["SubjectEntity"]), "awardWonBy") for row in base if row.get("Relation") == "awardWonBy"}
    if set(residual) != targets:
        raise RuntimeError(f"Residual coverage mismatch: {len(residual)} versus {len(targets)}")
    output = []
    for row in base:
        if row.get("Relation") != "awardWonBy":
            output.append(row)
            continue
        key = (str(row["SubjectEntity"]), "awardWonBy")
        output.append({**row, "ObjectEntities": union_values(canonical_objects(row), residual[key])})
    return output


def apply_minimal_consensus(base: list[dict], path: Path, min_support: int = 2) -> list[dict]:
    samples: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for row in read_jsonl(path):
        subject = str(row["SubjectEntity"])
        syntax = str(row["syntax"])
        if syntax in samples[subject]:
            raise RuntimeError(f"Duplicate v13 syntax response: {subject} / {syntax}")
        samples[subject][syntax] = parse_award_ledger(row)
    targets = [str(row["SubjectEntity"]) for row in base if row.get("Relation") == "awardWonBy"]
    if set(samples) != set(targets) or any(len(samples[s]) != 3 for s in targets):
        raise RuntimeError("V13 requires exactly three syntax responses for every award row")
    output = []
    for row in base:
        if row.get("Relation") != "awardWonBy":
            output.append(row)
            continue
        by_syntax = samples[str(row["SubjectEntity"])]
        agreed = aggregate_samples("awardWonBy", [by_syntax[k] for k in sorted(by_syntax)], min_count=min_support)
        output.append({**row, "ObjectEntities": union_values(canonical_objects(row), agreed)})
    return output


def parse_wikilist_response(row: dict) -> list[str]:
    output, seen = [], set()
    for line in raw_content(row).splitlines():
        line = line.strip().lstrip("|!").strip()
        if "||" not in line:
            continue
        fields = [clean_wikilist(field) for field in line.split("||")]
        year = next((field for field in fields if YEAR.fullmatch(field)), None)
        if not year:
            continue
        names = [field for field in fields if field != year and field and not YEAR.fullmatch(field)]
        if len(names) != 1:
            continue
        name = names[0]
        key = name.casefold()
        if len(name) > 160 or BAD.search(name) or key in {"recipient", "recipients", "winner", "winners"}:
            continue
        if key not in seen:
            seen.add(key)
            output.append(name)
    return output


def apply_v15(
    base: list[dict],
    slug_path: Path,
    ledger_path: Path,
    slug_prefix: str = "List_of_",
    min_unique_recipients: int = 50,
) -> list[dict]:
    slugs = {}
    for row in read_jsonl(slug_path):
        subject = str(row["SubjectEntity"])
        if subject in slugs:
            raise RuntimeError(f"Duplicate slug response: {subject}")
        slugs[subject] = parse_slug(raw_content(row))
    ledgers = {}
    for row in read_jsonl(ledger_path):
        subject = str(row["SubjectEntity"])
        if subject in ledgers:
            raise RuntimeError(f"Duplicate list response: {subject}")
        ledgers[subject] = parse_wikilist_response(row)
    targets = {str(row["SubjectEntity"]) for row in base if row.get("Relation") == "awardWonBy"}
    if set(slugs) != targets:
        raise RuntimeError(f"Slug coverage mismatch: {len(slugs)} versus {len(targets)}")
    output = []
    for row in base:
        if row.get("Relation") != "awardWonBy":
            output.append(row)
            continue
        subject = str(row["SubjectEntity"])
        alternate = ledgers.get(subject, [])
        qualifies = slugs[subject].startswith(slug_prefix) and len(set(alternate)) >= min_unique_recipients
        output.append({**row, "ObjectEntities": alternate if qualifies else canonical_objects(row)})
    return output


def write_checkpoint(rows: list[dict], path: Path, identity: str) -> None:
    write_jsonl(path, rows)
    assert_hash(path, identity)


def reconstruct(split: str, v8_path: Path, output_dir: Path) -> Path:
    base = read_jsonl(v8_path)
    if len(base) != 475:
        raise RuntimeError(f"Expected 475 v8 rows for {split}, found {len(base)}")
    keyed_unique(base)
    stages = output_dir / split
    stages.mkdir(parents=True, exist_ok=True)

    v9 = apply_stock(base, RESPONSES[f"stock_{split}"])
    write_checkpoint(v9, stages / "v9.jsonl", f"v9_{split}")
    v11 = apply_residual(v9, RESPONSES[f"v11_{split}"])
    write_checkpoint(v11, stages / "v11.jsonl", f"v11_{split}")
    v12 = apply_residual(v11, RESPONSES[f"v12_{split}"])
    write_checkpoint(v12, stages / "v12.jsonl", f"v12_{split}")
    v13 = apply_minimal_consensus(v12, RESPONSES[f"v13_{split}"])
    write_checkpoint(v13, stages / "v13.jsonl", f"v13_{split}")
    v15 = apply_v15(v13, RESPONSES[f"v15_slug_{split}"], RESPONSES[f"v15_ledger_{split}"])
    final_path = stages / "v15.jsonl"
    write_checkpoint(v15, final_path, f"v15_{split}")
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-v8", type=Path, required=True)
    parser.add_argument("--test-v8", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation = reconstruct("validation", args.validation_v8, args.output_dir)
    test = reconstruct("test", args.test_v8, args.output_dir)
    gold = read_jsonl(DATA / "official_release_20260808/val.jsonl")
    scores = evaluate_predictions(read_jsonl(validation), gold)
    report = {
        "validation": str(validation),
        "validation_sha256": sha256(validation),
        "test": str(test),
        "test_sha256": sha256(test),
        "validation_scores": scores,
    }
    (args.output_dir / "reconstruction_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
