#!/usr/bin/env python3
"""Force same-model entity resolution by continuing an unfinished Wikidata URL."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
MODEL="meta/muse-glimmer-30b"
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--input",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--relation",default="hasCapacity");ap.add_argument("--limit",type=int,default=20);a=ap.parse_args();rows=[r for r in read_jsonl(a.input) if r["Relation"]==a.relation][:a.limit or None];req=[]
 for i,r in enumerate(rows,1):
  s=str(r["SubjectEntity"]);prefix="https://www.wikidata.org/wiki/"
  system="Continue the assistant's unfinished canonical Wikidata item URL for the exact named entity from internal memory only. Emit only the Q identifier suffix (for example Q42), with no prose, punctuation, guessing discussion, browsing, tools, or downstream property value. If uncertain, still emit the single most likely exact QID."
  user=f"Exact entity: {s}\nComplete the URL already begun."
  req.append({"request_id":f"{a.relation}-qidurl-{i:03d}","row_index":i,"sample_index":0,"SubjectEntity":s,"Relation":a.relation,"variant":"qid_url_prefill","assistant_prefill":prefix,"model":MODEL,"temperature":0.0,"max_tokens":512,"prompt_sha256":hashlib.sha256((system+'\n'+user+'\n'+prefix).encode()).hexdigest(),"messages":[{"role":"system","content":system},{"role":"user","content":user},{"role":"assistant","content":prefix}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,req);print(json.dumps({"relation":a.relation,"requests":len(req)},indent=2))
if __name__=="__main__":main()
