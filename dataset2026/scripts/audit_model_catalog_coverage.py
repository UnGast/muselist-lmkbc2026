#!/usr/bin/env python3
"""Cross-reference a saved provider catalog with archived response artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_model_id(model_id: str) -> str:
    model_id = model_id.strip().lower()
    for suffix in (":free", ":batch"):
        if model_id.endswith(suffix):
            return model_id[: -len(suffix)]
    return model_id


def content(row: dict[str, Any]) -> str:
    value = row.get("raw", row.get("content", ""))
    return value if isinstance(value, str) else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    catalog_payload = json.loads(args.catalog.read_text())
    catalog_rows = catalog_payload.get("data", catalog_payload)
    if not isinstance(catalog_rows, list):
        raise SystemExit("Catalog must be a list or an object with a data list")

    evidence: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"response_rows": 0, "valid_rows": 0, "error_rows": 0, "paths": set()}
    )
    response_files = sorted(args.runs_root.rglob("*.responses.jsonl"))
    malformed_rows = 0
    for path in response_files:
        models_in_file: set[str] = set()
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed_rows += 1
                    continue
                model = str(row.get("model", "")).strip()
                if not model:
                    continue
                model = canonical_model_id(model)
                record = evidence[model]
                record["response_rows"] += 1
                record["error_rows"] += int(bool(row.get("error")))
                record["valid_rows"] += int(not row.get("error") and bool(content(row).strip()))
                models_in_file.add(model)
        for model in models_in_file:
            evidence[model]["paths"].add(str(path))

    coverage = []
    for row in catalog_rows:
        model_id = str(row.get("id", ""))
        canonical = canonical_model_id(model_id)
        record = evidence.get(canonical)
        coverage.append(
            {
                "id": model_id,
                "canonical_id": canonical,
                "name": row.get("name"),
                "hugging_face_id": row.get("hugging_face_id"),
                "description": row.get("description"),
                "archived_response_rows": record["response_rows"] if record else 0,
                "archived_valid_rows": record["valid_rows"] if record else 0,
                "archived_error_rows": record["error_rows"] if record else 0,
                "archived_response_files": sorted(record["paths"]) if record else [],
                "has_valid_archived_call": bool(record and record["valid_rows"]),
            }
        )

    called_canonical_ids = {row["canonical_id"] for row in coverage if row["has_valid_archived_call"]}
    report = {
        "purpose": "Catalog coverage only; parameter legality and task suitability require separate review.",
        "catalog": str(args.catalog),
        "catalog_sha256": sha256(args.catalog),
        "runs_root": str(args.runs_root),
        "response_files_scanned": len(response_files),
        "malformed_response_rows": malformed_rows,
        "catalog_entries": len(coverage),
        "catalog_canonical_models_with_valid_calls": len(called_canonical_ids),
        "coverage": coverage,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "coverage"},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
