#!/usr/bin/env python3
"""Smoke-test the award consensus submission builder on a tiny fixture."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_award_consensus_submission.py"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    smoke_root = ROOT / "runs" / "api_smoke" / "scads_20260626_award_consensus_builder_smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)
    work = smoke_root / "fixture"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    try:
        input_path = work / "input.jsonl"
        baseline_path = work / "baseline.jsonl"
        pack_dir = work / "packs"
        output_dir = work / "output"
        name = "smoke_award_consensus"

        input_rows = [
            {"SubjectEntity": "Example Prize", "Relation": "awardWonBy"},
            {"SubjectEntity": "Example Person", "Relation": "personHasCityOfDeath"},
        ]
        baseline_rows = [
            {
                "SubjectEntity": "Example Prize",
                "Relation": "awardWonBy",
                "ObjectEntities": ["Grace Hopper", "The Royal Society", "Royal Society"],
            },
            {
                "SubjectEntity": "Example Person",
                "Relation": "personHasCityOfDeath",
                "ObjectEntities": ["Example City"],
            },
        ]
        write_jsonl(input_path, input_rows)
        write_jsonl(baseline_path, baseline_rows)

        for stem, objects in [
            ("award_definition_s1", ["Ada Lovelace", "The Royal Society"]),
            ("award_precision_s5", ["Ada Lovelace", "ObjectEntities"]),
        ]:
            write_jsonl(
                pack_dir / f"{stem}.pack.jsonl",
                [
                    {
                        "request_id": f"{stem}-000",
                        "row_index": 1,
                        "sample_index": 0,
                        "SubjectEntity": "Example Prize",
                        "Relation": "awardWonBy",
                    }
                ],
            )
            write_jsonl(
                pack_dir / f"{stem}.responses.jsonl",
                [
                    {
                        "request_id": f"{stem}-000",
                        "row_index": 1,
                        "sample_index": 0,
                        "SubjectEntity": "Example Prize",
                        "Relation": "awardWonBy",
                        "content": json.dumps({"ObjectEntities": objects}),
                    }
                ],
            )

        subprocess.run(
            [
                sys.executable,
                str(BUILDER),
                "--baseline",
                str(baseline_path),
                "--input",
                str(input_path),
                "--pack-dir",
                str(pack_dir),
                "--output-dir",
                str(output_dir),
                "--name",
                name,
            ],
            cwd=ROOT,
            check=True,
        )

        submission_path = output_dir / f"{name}.jsonl"
        zip_path = output_dir / f"{name}.zip"
        report_path = output_dir / f"{name}.report.json"
        raw_changes_path = output_dir / f"{name}.raw_consensus.changes.tsv"
        clean_changes_path = output_dir / f"{name}.artifact_clean.changes.tsv"
        for path in [submission_path, zip_path, report_path, raw_changes_path, clean_changes_path]:
            if not path.exists():
                raise SystemExit(f"Expected output was not created: {path}")

        rows = read_jsonl(submission_path)
        if [row["SubjectEntity"] for row in rows] != ["Example Prize", "Example Person"]:
            raise SystemExit("Submission row order changed")
        if rows[0]["ObjectEntities"] != ["Ada Lovelace", "Grace Hopper", "Royal Society"]:
            raise SystemExit(f"Unexpected award objects: {rows[0]['ObjectEntities']}")
        if rows[1]["ObjectEntities"] != ["Example City"]:
            raise SystemExit(f"Unexpected non-award row change: {rows[1]}")

        with zipfile.ZipFile(zip_path) as archive:
            if archive.namelist() != ["submission.jsonl"]:
                raise SystemExit(f"Unexpected ZIP entries: {archive.namelist()}")

        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["raw_consensus_changed_rows"] != 1:
            raise SystemExit(f"Unexpected raw change count: {report['raw_consensus_changed_rows']}")
        if report["artifact_clean_changed_rows"] != 1:
            raise SystemExit(f"Unexpected clean change count: {report['artifact_clean_changed_rows']}")

        print(json.dumps({"status": "ok", "output_dir": str(output_dir)}, indent=2))
    except Exception:
        print(json.dumps({"status": "failed", "fixture_dir": str(work)}, indent=2))
        raise


if __name__ == "__main__":
    main()
