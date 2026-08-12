#!/usr/bin/env python3
"""Export capacity-blind semantic venue profile requests."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
MODEL="meta/muse-glimmer-30b"
SYSTEM="""Classify the named venue from internal memory and name semantics only. Do not recall, estimate, mention, or reason about its spectator capacity. Do not browse or use tools. Return JSON only:
{"sport":"primary sport or event family","level":"international|national|regional|college_school|community_club|unknown","form":"stadium|arena|ground|field|hall|track|complex|other","setting":"indoor|outdoor|mixed|unknown","country":"canonical country or null","era":"pre_1950|1950_1979|1980_1999|2000_plus|unknown"}
Use broad stable labels; never encode size or capacity in any field."""
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--input",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--limit",type=int,default=0);a=ap.parse_args();rows=[r for r in read_jsonl(a.input) if r["Relation"]=="hasCapacity"]
 if a.limit:rows=rows[:a.limit]
 req=[]
 for i,r in enumerate(rows,1):
  s=str(r["SubjectEntity"]);user=f"Venue: {s}\nReturn its capacity-blind semantic profile."
  req.append({"request_id":f"capacity-profile-{i:03d}","row_index":i,"sample_index":0,"SubjectEntity":s,"Relation":"hasCapacity","variant":"semantic_profile","model":MODEL,"temperature":0.0,"max_tokens":768,"prompt_sha256":hashlib.sha256((SYSTEM+'\n'+user).encode()).hexdigest(),"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":user}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,req);print(json.dumps({"requests":len(req),"capacity_blind":True},indent=2))
if __name__=="__main__":main()
