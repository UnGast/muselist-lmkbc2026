#!/usr/bin/env python3
"""Re-execute the archived improved-candidate request packs.

This is intentionally separate from the byte-exact archived-response replay:
hosted inference may change even with fixed prompts and temperature zero.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    data = here.parent.parent
    runner = data / "scripts" / "run_openai_prompt_pack.py"
    manifest = json.loads((here / "fresh_calls_manifest.json").read_text())
    if not args.plan_only and not os.environ.get("LMKBC_API_KEY"):
        raise SystemExit("Set LMKBC_API_KEY. Do not put credentials in this repository.")
    if not args.plan_only and not os.environ.get("LMKBC_API_BASE"):
        raise SystemExit("Set LMKBC_API_BASE, normally https://openrouter.ai/api/v1.")

    total = sum(entry["requests"] for entry in manifest["calls"])
    print(f"Planned calls: {total}")
    for entry in manifest["calls"]:
        pack = here / entry["pack"]
        output = args.output_dir / entry["output"]
        command = [
            sys.executable,
            str(runner),
            str(pack),
            "--output",
            str(output),
            "--model",
            manifest["model"],
            "--temperature",
            "0",
            "--max-tokens",
            str(entry["max_tokens"]),
            "--workers",
            str(args.workers),
            "--provider-order",
            entry["provider"],
            "--no-provider-fallbacks",
            "--require-parameters",
        ]
        if entry.get("reasoning_effort"):
            command += ["--reasoning-effort", entry["reasoning_effort"]]
        if entry.get("logprobs"):
            command += ["--logprobs"]
        if args.resume:
            command += ["--resume"]
        print(" ".join(command))
        if not args.plan_only:
            output.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
