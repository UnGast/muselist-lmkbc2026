#!/usr/bin/env python3
"""Build a deterministic balanced train gate for an edition/source round-trip verifier."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"
PATTERNS = [
    "runs/api_smoke/openrouter_muse_glimmer30b_award_multiframe_train10_20260811/evaluation_min2/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_award_wikipedia_list_*train10_20260812/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_award_directory_path_train10_20260812/evaluation/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_award_single_edition_*train10_20260812/evaluation/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_award_alphabet_partition_train10_20260812/evaluation_partial/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_award_role_partition_residual_train10_20260812/evaluation*/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_award_seed_graph_train10_20260811/evaluation/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_dynamic_award_expert_train10_20260811/**/**/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_award_latent_key_train10_20260811/evaluation/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_assistant_prefill_award_train10_20260812/evaluation*/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_assistant_prefill_award_partitioned_residual_train10_20260812/evaluation/*.predictions.jsonl",
    "runs/api_smoke/openrouter_muse_award_cross_effort_consensus_train10_20260812/evaluation_fixed/*__*.predictions.jsonl",
]
EXCLUDE = ("consensus", "leave_one", "union", "intersection", "generator", "verifier")


def stable_rank(subject: str, value: str) -> str:
    return hashlib.sha256(f"{subject}\0{value}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=5)
    args = parser.parse_args()

    paths = sorted({path for pattern in PATTERNS for path in Path(".").glob(pattern)})
    paths = [path for path in paths if not any(token in path.name for token in EXCLUDE)]
    values: dict[str, dict[str, str]] = defaultdict(dict)
    for path in paths + [args.base]:
        for row in read_jsonl(path):
            if row.get("Relation") != "awardWonBy":
                continue
            subject = str(row["SubjectEntity"])
            for value in canonical_objects(row):
                values[subject].setdefault(normalize_string(value), value)

    output = []
    gold_rows = [row for row in read_jsonl(args.gold) if row.get("Relation") == "awardWonBy"]
    for row_index, gold_row in enumerate(gold_rows, 1):
        subject = str(gold_row["SubjectEntity"])
        truth = {normalize_string(value) for value in canonical_objects(gold_row)}
        positives = [(norm, value) for norm, value in values[subject].items() if norm in truth]
        negatives = [(norm, value) for norm, value in values[subject].items() if norm not in truth]
        selected = sorted(positives, key=lambda item: stable_rank(subject, item[1]))[: args.per_class]
        selected += sorted(negatives, key=lambda item: stable_rank(subject, item[1]))[: args.per_class]
        for candidate_index, (norm, candidate) in enumerate(selected):
            system = (
                "Perform a closed-book bidirectional source-record check. A proposed award recipient is often a "
                "plausible trap. First reconstruct the exact edition/year or membership record and a concrete source "
                "surface key (official page title/path, list-table row, or encyclopedia record title). Then independently "
                "decode the recipient from that edition/source key. Return JSON only with keys verified, edition, "
                "source_key, reverse_recipient. Set verified true only when the reverse-decoded name is exactly the "
                "proposed candidate and you specifically remember the record. Otherwise use false and nulls. No web, "
                "tools, fame inference, approximate matches, or explanatory prose."
            )
            user = f"Exact award or honor: {subject}\nProposed direct recipient: {candidate}"
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            output.append({
                "request_id": f"award-roundtrip-{row_index:03d}-{candidate_index:02d}",
                "row_index": row_index,
                "candidate_index": candidate_index,
                "SubjectEntity": subject,
                "Relation": "awardWonBy",
                "candidate": candidate,
                "gate_label": norm in truth,
                "variant": "award_edition_source_roundtrip",
                "model": MODEL,
                "temperature": 0.0,
                "max_tokens": 1536,
                "messages": messages,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    manifest = {
        "purpose": "released-train-only balanced verifier gate",
        "requests": len(output),
        "positive": sum(bool(row["gate_label"]) for row in output),
        "negative": sum(not bool(row["gate_label"]) for row in output),
        "source_files": len(paths),
        "selection": "stable SHA-256, per subject and class",
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
