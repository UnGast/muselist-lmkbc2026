#!/usr/bin/env python3
"""Score biography-slug titles as evaluator-exact candidate labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote

from import_responses import raw_content
from lmkbc_utils import canonical_objects, normalize_string, read_jsonl

SLUG = re.compile(r"[A-Za-z0-9_()%.,'\-–]+")


def title(row: dict) -> str:
    try: value = str(json.loads(raw_content(row)).get("article_slug") or "").strip()
    except (json.JSONDecodeError, TypeError, AttributeError): return ""
    if not SLUG.fullmatch(value) or re.search(r"unknown|example|placeholder", value, re.I): return ""
    return unquote(value).replace("_", " ").strip()


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("responses", type=Path)
    parser.add_argument("--gold", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    truth = {row["SubjectEntity"]:{normalize_string(v) for v in canonical_objects(row)} for row in read_jsonl(args.gold) if row.get("Relation")=="awardWonBy"}
    details=[]
    for row in read_jsonl(args.responses):
        value=title(row); details.append({"subject":row["SubjectEntity"],"candidate":row["candidate"],"title":value,
                                          "is_exact":normalize_string(value) in truth[row["SubjectEntity"]]})
    nonempty=sum(bool(x["title"]) for x in details);exact=sum(bool(x["is_exact"]) for x in details);precision=exact/nonempty if nonempty else 0.0
    report={"responses_sha256":hashlib.sha256(args.responses.read_bytes()).hexdigest(),"rows":len(details),"nonempty":nonempty,
            "exact":exact,"precision":precision,"gate":"scale only if precision >= 0.85 and exact >= 5",
            "passes":precision>=0.85 and exact>=5,"details":details}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="details"},indent=2))


if __name__ == "__main__": main()
