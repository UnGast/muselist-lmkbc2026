#!/usr/bin/env python3
"""Sweep death-city agreement fallback variants over saved response files."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_sets = {
        "strict_place": [
            ("strict", "runs/api_smoke/scads_20260625_robust/deathcity_strict_s5.responses.jsonl"),
            ("place", "runs/api_smoke/scads_20260625_death_place_recall/deathcity_place_recall_s3.responses.jsonl"),
        ],
        "strict_consensus_place": [
            ("strict", "runs/api_smoke/scads_20260625_robust/deathcity_strict_s5.responses.jsonl"),
            ("consensus", "runs/api_smoke/scads_20260623_relentless/deathcity_consensus_s5.responses.jsonl"),
            ("place", "runs/api_smoke/scads_20260625_death_place_recall/deathcity_place_recall_s3.responses.jsonl"),
        ],
        "all_gemma": [
            ("strict1", "runs/api_smoke/scads_20260625_robust/deathcity_strict_s1.responses.jsonl"),
            ("strict5", "runs/api_smoke/scads_20260625_robust/deathcity_strict_s5.responses.jsonl"),
            ("consensus", "runs/api_smoke/scads_20260623_relentless/deathcity_consensus_s5.responses.jsonl"),
            ("place", "runs/api_smoke/scads_20260625_death_place_recall/deathcity_place_recall_s3.responses.jsonl"),
            ("biography", "runs/api_smoke/scads_20260625_death_biography/deathcity_biography_empty_s1.responses.jsonl"),
            ("recall30", "runs/api_smoke/scads_20260625_continue/deathcity_recall_s3_limit30.responses.jsonl"),
        ],
    }

    rows = []
    for mode in ["fallback_empty", "replace_empty_or_current", "replace_all"]:
        for source_name, sources in source_sets.items():
            for min_sources in [1, 2, 3]:
                if min_sources > len(sources):
                    continue
                for min_votes in [1, 2, 3, 4, 5]:
                    out = args.output_dir / f"death_{source_name}_{mode}_src{min_sources}_votes{min_votes}.jsonl"
                    cmd = [
                        ".venv/bin/python",
                        "scripts/deathcity_agreement_fallback.py",
                        "--input",
                        str(args.input),
                        "--min-sources",
                        str(min_sources),
                        "--min-votes",
                        str(min_votes),
                        "--mode",
                        mode,
                        "--max-candidates",
                        "1",
                        "--output",
                        str(out),
                    ]
                    for label, path in sources:
                        cmd.extend(["--source", f"{label}={path}"])
                    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
                    summary = json.loads(out.with_suffix(".summary.json").read_text())
                    changed = max(0, sum(1 for _ in out.with_suffix(".changes.tsv").open()) - 1)
                    rows.append(
                        {
                            "path": str(out),
                            "macro": summary["*** All Relations ***"]["macro-f1"],
                            "death": summary["personHasCityOfDeath"]["macro-f1"],
                            "p": summary["personHasCityOfDeath"]["macro-p"],
                            "r": summary["personHasCityOfDeath"]["macro-r"],
                            "changed": changed,
                            "sha": hashlib.sha256(out.read_bytes()).hexdigest(),
                        }
                    )

    rows.sort(key=lambda row: row["macro"], reverse=True)
    (args.output_dir / "sweep_results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    for row in rows[:30]:
        print(
            f"macro={row['macro']:.10f} death={row['death']:.10f} p={row['p']:.10f} "
            f"r={row['r']:.10f} changed={row['changed']:2d} sha={row['sha']} {row['path']}"
        )


if __name__ == "__main__":
    main()
