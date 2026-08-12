#!/usr/bin/env python3
"""Export batch counterfactual award-attribution prompts for candidate lists."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="meta/muse-glimmer-30b")
    args = parser.parse_args()
    awards = [str(r["SubjectEntity"]) for r in read_jsonl(args.input) if r.get("Relation") == "awardWonBy"]
    rows = [r for r in read_jsonl(args.candidates) if r.get("Relation") == "awardWonBy"]
    output = []
    for index, row in enumerate(rows, 1):
        subject = str(row["SubjectEntity"])
        candidates = [str(v) for v in row.get("ObjectEntities", [])]
        numbered_awards = "\n".join(f"A{i + 1}: {name}" for i, name in enumerate(awards))
        numbered_candidates = "\n".join(f"C{i + 1}: {name}" for i, name in enumerate(candidates))
        system = (
            "Closed-book counterfactual attribution audit. Use internal model knowledge only; no browsing, tools, search, or external facts. "
            "For every candidate entity, select the one listed award it specifically received, or NONE if it received none of them, or UNKNOWN if unsure. "
            "Do not infer membership merely because candidates were grouped under a target. Return JSON only as "
            '{"Attributions":{"C1":"A1","C2":"NONE","C3":"UNKNOWN"}} using only supplied candidate and award IDs.'
        )
        user = (f"Candidates were proposed for target award {awards.index(subject) + 1 if subject in awards else '?'} ({subject}), but the grouping may contain award-confusion errors.\n\n"
                f"Allowed awards:\n{numbered_awards}\n\nCandidates:\n{numbered_candidates}\n\nAttribute every candidate independently. JSON only.")
        output.append({"request_id": f"award-counterfactual-{index:03d}", "row_index": index,
            "sample_index": 0, "SubjectEntity": subject, "Relation": "awardWonBy",
            "variant": "counterfactual_attribution", "award_ids": awards, "candidate_values": candidates,
            "model": args.model, "temperature": 0.0, "max_tokens": 8192,
            "prompt_sha256": hashlib.sha256((system + "\n" + user).encode()).hexdigest(),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output)
    manifest = {"purpose": "Train-gated counterfactual award attribution", "input": str(args.input),
        "candidates": str(args.candidates), "output": str(args.output),
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(), "requests": len(output),
        "candidate_total": sum(len(r["candidate_values"]) for r in output), "award_choices": awards, "model": args.model}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
