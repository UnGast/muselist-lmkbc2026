#!/usr/bin/env python3
"""Check that the active-candidate pointer agrees with generated artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
POINTER = ROOT / "reproduction" / "final_candidate" / "active_candidate.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_artifact(label: str, record: dict[str, Any], required: bool = True) -> dict[str, Any]:
    path = ROOT / record["path"]
    if not path.exists():
        if required:
            raise FileNotFoundError(f"{label} is missing: {path}")
        return {"path": str(path), "present": False}
    actual = sha256(path)
    expected = record["sha256"]
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")
    return {"path": str(path), "present": True, "sha256": actual}


def main() -> None:
    pointer = json.loads(POINTER.read_text(encoding="utf-8"))
    system_id = pointer.get("system_id")
    if not isinstance(system_id, str) or not system_id:
        raise ValueError("active candidate has no system_id")

    report = {
        "system_id": system_id,
        "official_test_input": check_artifact(
            "official test input", pointer["official_test_input"]
        ),
        "predictions": check_artifact("predictions", pointer["outputs"]["predictions"]),
        "submission_zip": check_artifact(
            "submission ZIP", pointer["outputs"]["submission_zip"]
        ),
    }

    workspace_root = ROOT.parent
    required_doc_values = {
        "FINAL_CANDIDATE.md": [
            system_id,
            pointer["outputs"]["predictions"]["sha256"],
            pointer["outputs"]["submission_zip"]["sha256"],
        ],
        "AGENTS.md": [
            system_id,
            pointer["outputs"]["predictions"]["sha256"],
            pointer["outputs"]["submission_zip"]["sha256"],
        ],
        "paper/FINAL_CANDIDATE_DECISION.md": [system_id],
        "paper/FINAL_SYSTEM_MANIFEST.md": [system_id],
        "paper/FINAL_METHOD_FREEZE.md": [system_id],
    }
    for relative, expected_values in required_doc_values.items():
        path = workspace_root / relative
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        missing = [value for value in expected_values if value not in text]
        if missing:
            raise ValueError(f"{relative} is missing active-candidate values: {missing}")

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
