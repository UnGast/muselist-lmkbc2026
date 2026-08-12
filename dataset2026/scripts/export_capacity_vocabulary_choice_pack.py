#!/usr/bin/env python3
"""Export train-only constrained capacity-vocabulary choice prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from lmkbc_utils import parse_float, read_jsonl, write_jsonl


MODES = ("direct", "infobox", "elimination", "frequency")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_text(row: dict[str, Any]) -> str | None:
    objects = row.get("ObjectEntities", [])
    if not objects:
        return None
    value = objects[0]
    if isinstance(value, list):
        value = value[0] if value else None
    number = parse_float(value)
    if number is None or number <= 0:
        return None
    return f"{number:g}"


def mode_instruction(mode: str) -> str:
    if mode == "direct":
        return "Recall the exact venue and choose its most plausible official normal capacity from the allowed values."
    if mode == "infobox":
        return "Mentally complete this exact venue's encyclopedia/infobox capacity field, constrained to the allowed values."
    if mode == "elimination":
        return "Silently eliminate values inconsistent with this exact venue's identity, location, scale, and known usage."
    if mode == "frequency":
        return "Use venue-specific memory first; use the released frequency counts only as a tie-breaker."
    raise ValueError(mode)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--target-count", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--modes",
        default=",".join(MODES),
        help="Comma-separated subset of direct,infobox,elimination,frequency.",
    )
    args = parser.parse_args()

    modes = tuple(item.strip() for item in args.modes.split(",") if item.strip())
    unknown_modes = set(modes) - set(MODES)
    if not modes or unknown_modes:
        raise SystemExit(f"modes must be a non-empty subset of {MODES}")

    capacity_rows = [row for row in read_jsonl(args.train) if row.get("Relation") == "hasCapacity"]
    targets = capacity_rows[: args.target_count]
    target_keys = {(row["SubjectEntity"], row["Relation"]) for row in targets}
    pool = [row for row in capacity_rows[args.target_count :] if (row["SubjectEntity"], row["Relation"]) not in target_keys]
    counts = Counter(value for row in pool if (value := numeric_text(row)))
    candidates = sorted(counts, key=lambda value: float(value))
    candidate_set = set(candidates)
    rendered_candidates = ", ".join(candidates)
    rendered_frequencies = ", ".join(f"{value} (seen {counts[value]}x)" for value in candidates)

    requests = []
    for index, target in enumerate(targets, start=1):
        for mode in modes:
            listing = rendered_frequencies if mode == "frequency" else rendered_candidates
            system = (
                "You answer closed-book venue facts without browsing. The allowed values come only from other released "
                "training rows. Never invent a value outside the list. Return exactly one JSON object and no explanation."
            )
            user = (
                f"Exact venue: {target['SubjectEntity']}\nRelation: normal spectator/event capacity\n"
                f"Allowed capacity values: [{listing}]\n{mode_instruction(mode)}\n"
                'Return exactly {"capacity":"VALUE"}, where VALUE is copied verbatim from the allowed list.'
            )
            requests.append(
                {
                    "request_id": f"capacity-{index:03d}-{mode}",
                    "SubjectEntity": target["SubjectEntity"],
                    "Relation": "hasCapacity",
                    "mode": f"capacity_vocabulary_{mode}",
                    "candidate_values": candidates,
                    "candidate_frequencies": dict(sorted(counts.items(), key=lambda item: float(item[0]))),
                    "model": args.model,
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                }
            )

    # Audit only; target labels never influence request construction.
    target_coverage = sum(
        any(
            abs(float(candidate) - float(numeric_text(target))) / float(numeric_text(target)) <= 0.05
            for candidate in candidate_set
        )
        for target in targets
        if numeric_text(target)
    )
    write_jsonl(args.output, requests)
    manifest = {
        "purpose": "Train-only constrained capacity-vocabulary selection gate.",
        "train": str(args.train),
        "train_sha256": sha256(args.train),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "model": args.model,
        "target_policy": f"first {args.target_count} capacity rows",
        "candidate_policy": "unique positive values from later capacity rows only",
        "target_labels_used_to_construct_prompts": False,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "candidate_frequencies": dict(sorted(counts.items(), key=lambda item: float(item[0]))),
        "target_coverage_within_5pct_audit_only": target_coverage,
        "target_count": len(targets),
        "modes": modes,
        "request_count": len(requests),
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
