#!/usr/bin/env python3
"""Export venue heritage identity then capacity-record completion."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl
MODEL="meta/muse-glimmer-30b"
def h(m): return hashlib.sha256(json.dumps(m,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--input",type=Path); ap.add_argument("--heritage-responses",type=Path); ap.add_argument("--output",type=Path,required=True); ap.add_argument("--limit",type=int,default=20); ap.add_argument("--chronology",action="store_true"); a=ap.parse_args(); out=[]
 if a.input:
  rows=[r for r in read_jsonl(a.input) if r.get("Relation")=="hasCapacity"][:a.limit or None]
  for i,r in enumerate(rows,1):
   s=str(r["SubjectEntity"]); sys='Reconstruct a venue heritage authority record from internal memory only, without mentioning or estimating capacity. Return JSON only: {"opened_year":integer|null,"architect_or_builder":string|null,"predecessor_or_project_name":string|null,"venue_type":string|null}. No browsing or tools; use null for unknown fields.'; m=[{"role":"system","content":sys},{"role":"user","content":f"Exact venue: {s}"}]
   out.append({"request_id":f"capacity-heritage-{i:03d}","row_index":i,"sample_index":0,"SubjectEntity":s,"Relation":"hasCapacity","variant":"heritage_identity","model":MODEL,"temperature":0.0,"max_tokens":512,"prompt_sha256":h(m),"messages":m})
 elif a.heritage_responses:
  for r in read_jsonl(a.heritage_responses):
   s=str(r["SubjectEntity"]); heritage=raw_content(r).strip()
   if a.chronology:
    prefix=f'VENUE CAPACITY CHRONOLOGY\nName: {s}\nIdentity record: {heritage}\n- opening-era listed capacity: '
    sys='Continue the assistant\'s unfinished venue capacity chronology from internal memory only. Write exactly three lines: the unfinished opening-era line, then "- post-renovation listed capacity:", then "- current/standard listed capacity:". After each colon emit one exact ungrouped integer or UNKNOWN. Distinct historical values are allowed. Do not estimate from venue type, year, tenant, attendance, population, or nearby venues. No browsing, tools, commas, units, ranges, or prose.'
    variant='heritage_capacity_chronology'
   else:
    prefix=f'VENUE HERITAGE REGISTER\nName: {s}\nIdentity record: {heritage}\nStandard spectator capacity: '
    sys='Continue the assistant\'s unfinished venue heritage/engineering register from internal memory only. Verify the identity record and emit only one exact ungrouped integer and a newline. If the exact standard spectator capacity is not specifically remembered, emit UNKNOWN. Do not estimate from venue type, opening year, tenant, attendance, population, or nearby venues. No browsing, tools, prose, commas, units, or alternatives.'
    variant='heritage_capacity'
   m=[{"role":"system","content":sys},{"role":"user","content":f"Complete the capacity field for exact venue: {s}"},{"role":"assistant","content":prefix}]
   out.append({"request_id":r["request_id"].replace("heritage",variant),"row_index":r["row_index"],"sample_index":0,"SubjectEntity":s,"Relation":"hasCapacity","variant":variant,"assistant_prefill":prefix,"model":MODEL,"temperature":0.0,"max_tokens":512,"prompt_sha256":h(m),"messages":m})
 else: raise SystemExit('provide a stage input')
 a.output.parent.mkdir(parents=True,exist_ok=True); write_jsonl(a.output,out); print(json.dumps({"requests":len(out)},indent=2))
if __name__=='__main__': main()
