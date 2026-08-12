#!/usr/bin/env python3
"""Export coarse geography and context probes for death-city lattice recall."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
MODEL="meta/muse-glimmer-30b"
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--input",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--limit",type=int,default=20);a=ap.parse_args();rows=[r for r in read_jsonl(a.input) if r.get("Relation")=="personHasCityOfDeath"][:a.limit or None];req=[]
 probes={"country_region":"Return JSON with the country and first-level region/province/state where this person died, without naming a city: {\"country\":string|null,\"region\":string|null}.","context_type":"Return JSON classifying the death setting from memory: {\"setting\":one of [hospital,residence,public_event,travel,care_facility,military,unknown],\"local_clue\":a non-city institution or regional clue or null}. Do not name a city."}
 for i,r in enumerate(rows,1):
  s=str(r["SubjectEntity"])
  for j,(v,inst) in enumerate(probes.items()):
   system="You are a biographical indexing specialist using internal memory only. "+inst+" No browsing, tools, prose, or invented certainty."
   user=f"Person: {s}"
   req.append({"request_id":f"death-lattice-{i:03d}-{j:02d}-{v}","row_index":i,"sample_index":j,"SubjectEntity":s,"Relation":"personHasCityOfDeath","variant":v,"model":MODEL,"temperature":0.0,"max_tokens":768,"prompt_sha256":hashlib.sha256((system+'\n'+user).encode()).hexdigest(),"messages":[{"role":"system","content":system},{"role":"user","content":user}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,req);print(json.dumps({"subjects":len(rows),"requests":len(req)},indent=2))
if __name__=="__main__":main()
