#!/usr/bin/env python3
"""Strictly parse recipient/year rows following an official breadcrumb."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl

YEAR=re.compile(r"(?:18|19|20)\d{2}(?:[-–](?:\d{2}|\d{4}))?")
BAD=re.compile(r"unknown|uncertain|maybe|possibly|nominee|breadcrumb|home|archive|recipient",re.I)


def main():
 p=argparse.ArgumentParser();p.add_argument("responses",type=Path);p.add_argument("--subjects-from",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();by={}
 for r in read_jsonl(a.responses):
  vals=[];seen=set()
  for line in raw_content(r).splitlines():
   fields=[x.strip(" |") for x in line.split("||")]
   if len(fields)!=2 or not YEAR.fullmatch(fields[1]) or not fields[0] or BAD.search(fields[0]) or len(fields[0])>160:continue
   k=fields[0].casefold()
   if k not in seen:seen.add(k);vals.append(fields[0])
  by[r["SubjectEntity"]]=vals
 rows=[{"SubjectEntity":r["SubjectEntity"],"Relation":"awardWonBy","ObjectEntities":by.get(r["SubjectEntity"],[])} for r in read_jsonl(a.subjects_from) if r.get("Relation")=="awardWonBy"]
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,rows);print({"rows":len(rows),"recipients":sum(len(r["ObjectEntities"]) for r in rows)})


if __name__=="__main__":main()
