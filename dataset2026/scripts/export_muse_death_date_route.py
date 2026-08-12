#!/usr/bin/env python3
"""Export a two-stage death-date-conditioned city recall route."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"


def digest(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def parse_date(raw: str) -> str:
    # Accept only an explicit ISO date, never a bare year or prose-derived date.
    matches = re.findall(r"(?<!\d)(1[0-9]{3}|20[0-2][0-9])-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])(?!\d)", raw)
    return "-".join(matches[-1]) if matches else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path)
    ap.add_argument("--date-responses", type=Path)
    ap.add_argument("--base-empty-from", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    requests = []
    if args.input:
        rows = [r for r in read_jsonl(args.input) if r.get("Relation") == "personHasCityOfDeath"][: args.limit or None]
        if args.base_empty_from:
            base_rows = [r for r in read_jsonl(args.base_empty_from) if r.get("Relation") == "personHasCityOfDeath"]
            allowed = {str(r["SubjectEntity"]) for r in base_rows}
            nonempty = {str(r["SubjectEntity"]) for r in base_rows if r.get("ObjectEntities")}
            rows = [r for r in rows if str(r["SubjectEntity"]) in allowed and str(r["SubjectEntity"]) not in nonempty]
        for i, row in enumerate(rows, 1):
            subject = str(row["SubjectEntity"])
            system = (
                "You are completing only the exact death-date field of a biographical authority record from internal memory. "
                "Do not mention or infer any place. No browsing or tools. Return JSON only: "
                '{"death_date":"YYYY-MM-DD"} or {"death_date":null}. '
                "Use null for a living person, an uncertain identity, or when the complete exact date is not specifically remembered."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Exact person: {subject}"}]
            requests.append({"request_id": f"death-date-{i:03d}", "row_index": i, "sample_index": 0,
                "SubjectEntity": subject, "Relation": "personHasCityOfDeath", "variant": "death_date_only",
                "model": MODEL, "temperature": 0.0, "max_tokens": 256, "prompt_sha256": digest(messages), "messages": messages})
    elif args.date_responses:
        for row in read_jsonl(args.date_responses):
            subject = str(row["SubjectEntity"])
            date = parse_date(raw_content(row))
            if not date:
                continue
            prefix = f"{subject} ({date}): died in "
            system = (
                "Continue the assistant's unfinished biographical death-index entry from internal memory only. "
                "The supplied exact death date is a tentative same-model recall key; verify it internally. Emit only the canonical English "
                "city or municipality name followed by a period. If the date or city is not specifically remembered, emit UNKNOWN. "
                "Do not substitute birthplace, residence, workplace, hospital affiliation, burial place, country, or region. No browsing, tools, or prose."
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Complete the death-place entry for exact person: {subject}"},
                        {"role": "assistant", "content": prefix}]
            requests.append({"request_id": row["request_id"].replace("death-date", "death-date-city"), "row_index": row["row_index"],
                "sample_index": 0, "SubjectEntity": subject, "Relation": "personHasCityOfDeath", "variant": "date_conditioned_city",
                "recalled_death_date": date, "assistant_prefill": prefix, "model": MODEL, "temperature": 0.0, "max_tokens": 256,
                "prompt_sha256": digest(messages), "messages": messages})
    else:
        raise SystemExit("Provide --input for stage one or --date-responses for stage two")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, requests)
    print(json.dumps({"requests": len(requests), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
