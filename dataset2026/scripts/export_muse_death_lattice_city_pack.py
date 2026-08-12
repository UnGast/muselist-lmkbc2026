#!/usr/bin/env python3
"""Export city-resolution calls conditioned on coarse saved geography."""
from __future__ import annotations
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
MODEL="meta/muse-glimmer-30b"
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--responses",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);a=ap.parse_args();g=defaultdict(dict);idx={}
 for r in read_jsonl(a.responses):g[r["SubjectEntity"]][r["variant"]]=raw_content(r);idx[r["SubjectEntity"]]=r["row_index"]
 req=[]
 for s in sorted(g,key=idx.get):
  system="You are a local obituary archivist. Using internal memory plus the supplied coarse lattice, resolve the exact municipality where the person died. The lattice may be wrong: correct it from memory when necessary. Emit only JSON {\"city\":\"canonical municipality\"} or {\"city\":null}. Distinguish residence and burial from death place. No browsing, tools, or prose."
  user=f"Person: {s}\nCountry/region trace: {g[s].get('country_region','')}\nContext trace: {g[s].get('context_type','')}"
  req.append({"request_id":f"death-lattice-city-{int(idx[s]):03d}","row_index":idx[s],"sample_index":0,"SubjectEntity":s,"Relation":"personHasCityOfDeath","variant":"lattice_city","model":MODEL,"temperature":0.0,"max_tokens":768,"prompt_sha256":hashlib.sha256((system+'\n'+user).encode()).hexdigest(),"messages":[{"role":"system","content":system},{"role":"user","content":user}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,req);print(json.dumps({"requests":len(req)},indent=2))
if __name__=="__main__":main()
