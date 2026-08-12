#!/usr/bin/env python3
"""Collapse award candidate support to five reproducible independent generator views."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


FAMILIES = {
    "prefill_tsv": "evaluation_minimal_uncapped/tsv_ledger.predictions.jsonl",
    "prefill_json": "evaluation_minimal_uncapped/json_ledger.predictions.jsonl",
    "prefill_wikitext": "evaluation_minimal_uncapped/wikitext_ledger.predictions.jsonl",
    "wikipedia_sample1": "openrouter_muse_award_wikipedia_list_multisample_train10_20260812/sample1.predictions.jsonl",
    "wikipedia_sample2": "openrouter_muse_award_wikipedia_list_multisample_train10_20260812/sample2.predictions.jsonl",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in read_jsonl(args.audit):
        sources = row.get("sources", [])
        hits = [name for name, suffix in FAMILIES.items() if any(str(path).endswith(suffix) for path in sources)]
        clone = dict(row)
        clone["independent_family_hits"] = hits
        clone["independent_family_support"] = len(hits)
        clone["passes_unanimous_5of5"] = len(hits) == 5
        rows.append(clone)
    output = args.output_dir / "audit.jsonl"
    write_jsonl(output, rows)
    residual = [row for row in rows if row["kind"] != "exact_base_string"]
    report = {
        "audit_sha256": hashlib.sha256(args.audit.read_bytes()).hexdigest(),
        "families": FAMILIES,
        "policy": "candidate must occur in all five independent reproducible generator views",
        "thresholds": {
            str(threshold): {
                "passing_residual": sum(row["independent_family_support"] >= threshold for row in residual),
                "by_kind": {
                    kind: sum(
                        row["kind"] == kind and row["independent_family_support"] >= threshold
                        for row in residual
                    )
                    for kind in ("alias_of_covered_gold_entity", "new_gold_entity", "not_gold")
                },
            }
            for threshold in range(1, 6)
        },
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
