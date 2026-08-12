#!/usr/bin/env python3
"""Strictly parse one-cell canonical-label CSV continuations."""
from __future__ import annotations

import argparse
import csv
import io
import re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl

BAD=re.compile(r"recipientlabel|unknown|uncertain|maybe|possibly|award|prize|nominee|query|select|filter|http|\?",re.I)


def main():
 p=argparse.ArgumentParser();p.add_argument("responses",type=Path);p.add_argument("--subjects-from",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();by={};seen={}
 for r in read_jsonl(a.responses):
  s=r["SubjectEntity"];vals=by.setdefault(s,[]);ss=seen.setdefault(s,set())
  for row in csv.reader(io.StringIO(raw_content(r))):
   if len(row)!=1:continue
   v=row[0].strip()
   if not v or len(v)>160 or BAD.search(v) or re.fullmatch(r"\d+",v):continue
   k=v.casefold()
   if k not in ss:ss.add(k);vals.append(v)
 rows=[{"SubjectEntity":r["SubjectEntity"],"Relation":"awardWonBy","ObjectEntities":by.get(r["SubjectEntity"],[])} for r in read_jsonl(a.subjects_from) if r.get("Relation")=="awardWonBy"]
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,rows);print({"rows":len(rows),"recipients":sum(len(r["ObjectEntities"]) for r in rows)})


if __name__=="__main__":main()
