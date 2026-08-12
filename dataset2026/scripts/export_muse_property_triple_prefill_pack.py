#!/usr/bin/env python3
"""Continue an unfinished Wikidata triple from same-model URL-prefilled QIDs."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
MODEL="meta/muse-glimmer-30b";PROPS={"hasCapacity":"P1083","hasArea":"P2046","personHasCityOfDeath":"P20"}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("qid_responses",type=Path);ap.add_argument("--output",type=Path,required=True);a=ap.parse_args();req=[]
 for r in read_jsonl(a.qid_responses):
  raw=raw_content(r);m=re.search(r"\bQ[1-9][0-9]*\b",raw.upper());qid=m.group(0) if m else "";rel=r["Relation"];prop=PROPS[rel];s=r["SubjectEntity"]
  if not qid:continue
  prefix=f'wd:{qid} wdt:{prop} "'
  fmt={"hasCapacity":"one exact ungrouped integer","hasArea":"one exact square-kilometre decimal or integer","personHasCityOfDeath":"one canonical English city label"}[rel]
  system=f"Continue the assistant's unfinished Wikidata-style triple from internal memory only. Verify that {qid} denotes the supplied entity, then emit only {fmt} and the closing quote. No prose, alternatives, browsing, tools, inference from type, or other properties."
  user=f"Exact entity: {s}\nComplete its {rel} property in the triple already begun."
  req.append({"request_id":r["request_id"].replace("qidurl","propertytriple"),"row_index":r["row_index"],"sample_index":0,"SubjectEntity":s,"Relation":rel,"variant":"qid_property_triple_prefill","recalled_qid":qid,"assistant_prefill":prefix,"model":MODEL,"temperature":0.0,"max_tokens":512,"prompt_sha256":hashlib.sha256((system+'\n'+user+'\n'+prefix).encode()).hexdigest(),"messages":[{"role":"system","content":system},{"role":"user","content":user},{"role":"assistant","content":prefix}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,req);print(json.dumps({"requests":len(req),"qid_coverage":len(req)},indent=2))
if __name__=="__main__":main()
