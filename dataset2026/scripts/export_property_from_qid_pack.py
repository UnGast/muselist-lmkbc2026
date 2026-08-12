#!/usr/bin/env python3
"""Export closed-book Wikidata-property requests from saved same-model QIDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from lmkbc_utils import read_jsonl, write_jsonl


PROPERTY = {
    "hasArea": ("P2046", "one decimal or integer string in square kilometres"),
    "hasCapacity": ("P1083", "one integer string for maximum spectator capacity"),
    "personHasCityOfDeath": ("P20", "one English city label"),
}

SYSTEM = """Complete a Wikidata-style property from internal model memory only.
The QID was recalled by the same model and is tentative. Verify that it matches the supplied subject; ignore it if inconsistent.
Do not use tools, retrieval, web search, or external sources. Do not infer from entity type or nearby facts.
Return JSON only with this exact schema: {"ObjectEntities":["answer"]}.
Return an empty list when the identity or exact property value is not specifically remembered."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_object(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(raw[start : end + 1])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    return {}


def recalled_qid(raw: str) -> str:
    parsed = parse_object(raw)
    candidate = str(parsed.get("qid", "")).upper().strip()
    if re.fullmatch(r"Q[1-9][0-9]*", candidate):
        return candidate
    match = re.search(r"\bQ[1-9][0-9]*\b", raw.upper())
    return match.group(0) if match else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("qid_responses", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-4-31B-it")
    args = parser.parse_args()

    requests = []
    for row in read_jsonl(args.qid_responses):
        relation = row["Relation"]
        if relation not in PROPERTY:
            raise SystemExit(f"Unsupported relation: {relation}")
        qid = recalled_qid(str(row.get("raw", "")))
        prop, answer_format = PROPERTY[relation]
        subject = row["SubjectEntity"]
        messages = [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"SubjectEntity: {subject}\n"
                    f"Tentative same-model Wikidata item: {qid or '[unknown]'}\n"
                    f"Relation: {relation}\n"
                    f"Wikidata property: {prop}\n"
                    f"Required answer: {answer_format}.\n"
                    f"Complete the statement `wd:{qid or 'Q?'} wdt:{prop} ?value`. "
                    "Return only the required JSON."
                ),
            },
        ]
        requests.append(
            {
                "request_id": row["request_id"].replace("-qid", "-property"),
                "row_index": row["row_index"],
                "sample_index": 0,
                "SubjectEntity": subject,
                "Relation": relation,
                "calibration_mode": "qid_property",
                "mode": "same_model_qid_property_completion",
                "recalled_qid": qid,
                "qid_response_request_id": row["request_id"],
                "model": args.model,
                "temperature": 0.0,
                "max_tokens": 128,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
                ).hexdigest(),
                "messages": messages,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    qid_count = sum(bool(row["recalled_qid"]) for row in requests)
    manifest = {
        "purpose": "Same-model closed-book Wikidata property completion from tentative recalled QIDs.",
        "qid_responses": str(args.qid_responses),
        "qid_responses_sha256": sha256(args.qid_responses),
        "output": str(args.output),
        "output_sha256": sha256(args.output),
        "request_count": len(requests),
        "recalled_qid_count": qid_count,
        "model": args.model,
        "properties": {relation: value[0] for relation, value in PROPERTY.items()},
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
