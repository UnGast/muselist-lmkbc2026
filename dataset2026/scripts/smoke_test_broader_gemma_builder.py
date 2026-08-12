#!/usr/bin/env python3
"""Smoke-test broader Gemma probe builder on a tiny fixture."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_broader_gemma_submission_probes.py"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    smoke_root = ROOT / "runs" / "api_smoke" / "scads_20260626_broader_gemma_builder_smoke"
    work = smoke_root / "fixture"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    try:
        input_path = work / "input.jsonl"
        baseline_path = work / "baseline.jsonl"
        pack_dir = work / "packs"
        output_dir = work / "output"
        input_rows = [
            {"SubjectEntity": "Example Island", "Relation": "hasArea"},
            {"SubjectEntity": "Example Stadium", "Relation": "hasCapacity"},
            {"SubjectEntity": "Example Person", "Relation": "personHasCityOfDeath"},
            {"SubjectEntity": "Example Prize", "Relation": "awardWonBy"},
        ]
        baseline_rows = [
            {"SubjectEntity": "Example Island", "Relation": "hasArea", "ObjectEntities": ["10"]},
            {"SubjectEntity": "Example Stadium", "Relation": "hasCapacity", "ObjectEntities": ["1000"]},
            {"SubjectEntity": "Example Person", "Relation": "personHasCityOfDeath", "ObjectEntities": []},
            {"SubjectEntity": "Example Prize", "Relation": "awardWonBy", "ObjectEntities": ["Ada Lovelace"]},
        ]
        write_jsonl(input_path, input_rows)
        write_jsonl(baseline_path, baseline_rows)

        fixtures = [
            ("area_single_s3", 1, "Example Island", "hasArea", ["123"]),
            ("capacity_context_s3", 2, "Example Stadium", "hasCapacity", ["5000"]),
            ("deathcity_strict_s5", 3, "Example Person", "personHasCityOfDeath", ["Paris"]),
        ]
        for stem, row_index, subject, relation, values in fixtures:
            write_jsonl(
                pack_dir / f"{stem}.pack.jsonl",
                [
                    {
                        "request_id": f"{stem}-000",
                        "row_index": row_index,
                        "sample_index": 0,
                        "SubjectEntity": subject,
                        "Relation": relation,
                    }
                ],
            )
            write_jsonl(
                pack_dir / f"{stem}.responses.jsonl",
                [
                    {
                        "request_id": f"{stem}-000",
                        "row_index": row_index,
                        "sample_index": 0,
                        "SubjectEntity": subject,
                        "Relation": relation,
                        "content": json.dumps({"ObjectEntities": values}),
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
                "--name-prefix",
                "smoke_broader_gemma",
            ],
            cwd=ROOT,
            check=True,
        )

        report_path = output_dir / "smoke_broader_gemma.report.json"
        if not report_path.exists():
            raise SystemExit(f"Missing report: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if len(report["probes"]) != 3:
            raise SystemExit(f"Unexpected probe count: {len(report['probes'])}")

        for probe_name, probe in report["probes"].items():
            rows = read_jsonl(Path(probe["jsonl"]))
            if [row["SubjectEntity"] for row in rows] != [row["SubjectEntity"] for row in input_rows]:
                raise SystemExit(f"Row order changed for {probe_name}")
            if probe["changed_rows"] != 1:
                raise SystemExit(f"Unexpected changed_rows for {probe_name}: {probe['changed_rows']}")
            with zipfile.ZipFile(probe["zip"]) as archive:
                if archive.namelist() != ["submission.jsonl"]:
                    raise SystemExit(f"Unexpected ZIP entries for {probe_name}: {archive.namelist()}")
            award_row = next(row for row in rows if row["Relation"] == "awardWonBy")
            if award_row["ObjectEntities"] != ["Ada Lovelace"]:
                raise SystemExit(f"Award row changed unexpectedly for {probe_name}: {award_row}")

        print(json.dumps({"status": "ok", "output_dir": str(output_dir)}, indent=2))
    except Exception:
        print(json.dumps({"status": "failed", "fixture_dir": str(work)}, indent=2))
        raise


if __name__ == "__main__":
    main()
