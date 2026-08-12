#!/usr/bin/env python3
"""Run current-best submission prompt packs locally with MLX."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "runs" / "submission_packs"


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def load_manifest(pack: Path) -> dict:
    manifest = pack.with_suffix(".manifest.json")
    if not manifest.exists():
        raise FileNotFoundError(f"Missing manifest for {pack}: {manifest}")
    return json.loads(manifest.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack-dir", type=Path, default=PACK_DIR)
    parser.add_argument("--only", default="", help="Comma-separated pack name substrings to run")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    packs = sorted(
        pack
        for pack in args.pack_dir.glob("test_*.jsonl")
        if not pack.name.endswith(".responses.jsonl")
    )
    if args.only:
        wanted = [item.strip() for item in args.only.split(",") if item.strip()]
        packs = [pack for pack in packs if any(item in pack.name for item in wanted)]
    if not packs:
        raise SystemExit(f"No packs found in {args.pack_dir}")

    for pack in packs:
        manifest = load_manifest(pack)
        expected = int(manifest["request_count"])
        output = pack.with_suffix(".responses.jsonl")
        completed = count_lines(output)
        if completed >= expected:
            print(f"Skipping {pack.name}: {completed}/{expected} responses already present")
            continue

        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_mlx_prompt_pack.py"),
            str(pack),
            "--model",
            str(manifest["model"]),
            "--output",
            str(output),
            "--resume",
        ]
        print(f"Running {pack.name}: {completed}/{expected} -> {output.name}")
        print("+ " + " ".join(command))
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
