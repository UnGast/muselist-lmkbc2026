#!/usr/bin/env python3
"""Import conservative indirect death-city adjudications."""
from __future__ import annotations
import argparse,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("responses",type=Path); ap.add_argument("--output",type=Path,required=True); args=ap.parse_args(); rows=[]
    for r in read_jsonl(args.responses):
        raw=raw_content(r); city=None
        try: city=json.loads(raw).get("city")
        except Exception:
            m=re.search(r'"city"\s*:\s*"([^"]+)"',raw); city=m.group(1) if m else None
        vals=[str(city).strip()] if city and str(city).strip().lower() not in {"null","unknown"} else []
        rows.append({"SubjectEntity":r["SubjectEntity"],"Relation":"personHasCityOfDeath","ObjectEntities":vals})
    args.output.parent.mkdir(parents=True,exist_ok=True); write_jsonl(args.output,rows); print(json.dumps({"rows":len(rows),"nonempty":sum(bool(r["ObjectEntities"]) for r in rows)},indent=2))
if __name__=="__main__": main()
