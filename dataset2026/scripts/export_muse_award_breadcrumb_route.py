#!/usr/bin/env python3
"""Recover an official-site recipient breadcrumb for unresolved award directories."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"


def identity(raw: str) -> dict:
    try: value = json.loads(raw)
    except json.JSONDecodeError: return {}
    body = str(value.get("awarding_body") or "").strip()
    url = value.get("directory_url")
    return value if body and not url else {}


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument("path_responses",type=Path);parser.add_argument("--output",type=Path,required=True);args=parser.parse_args();out=[]
    for row in read_jsonl(args.path_responses):
        data=identity(raw_content(row))
        if not data: continue
        subject=str(row["SubjectEntity"]);body=str(data["awarding_body"])
        prefix=f"OFFICIAL SITE NAVIGATION\nIssuer: {body}\nHome > "
        system=("Continue the exact remembered navigation breadcrumb on the awarding body's official website to the page "
                "whose primary content is the archive/list of direct recipients of this exact award. Then emit the page's "
                "visible recipient entries as `recipient || year`, one per line. Use internal pretrained memory only. If no "
                "exact breadcrumb/page is specifically remembered, emit nothing. No guessed URL, browsing, tools, nominees, "
                "related awards, prose, or plausible famous people.")
        messages=[{"role":"system","content":system},{"role":"user","content":f"Exact award: {subject}\nContinue the official-site breadcrumb and archive."},{"role":"assistant","content":prefix}]
        out.append({"request_id":f"award-breadcrumb-{row['row_index']:03d}","row_index":row["row_index"],"sample_index":0,
                    "SubjectEntity":subject,"Relation":"awardWonBy","awarding_body":body,"variant":"official_breadcrumb",
                    "assistant_prefill":prefix,"model":MODEL,"temperature":0.0,"max_tokens":8192,"messages":messages,
                    "prompt_sha256":hashlib.sha256(json.dumps(messages,sort_keys=True,ensure_ascii=False).encode()).hexdigest()})
    args.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(args.output,out);print(json.dumps({"requests":len(out)},indent=2))


if __name__=="__main__":main()
