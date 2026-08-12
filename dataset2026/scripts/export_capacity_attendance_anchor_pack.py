#!/usr/bin/env python3
"""Export record-attendance anchored capacity reconstruction prompts."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl

VIEWS={
 'record_event':'sports attendance-record statistician',
 'club_archive':'club and venue match-program archivist',
 'safety_ledger':'stadium licensing and crowd-safety historian',
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  for j,(view,role) in enumerate(VIEWS.items()):
   system=(f'You are a {role}. Work closed-book from internal memory only; no browsing, retrieval, tools, or external sources. '
    'Do not begin with a direct capacity guess. First silently reconstruct a specifically remembered record attendance, sell-out crowd, inaugural match, tenant event, or licensing figure tied to the exact venue. Distinguish attendance from configured capacity, standing-era figures from the relevant venue, and similarly named old/new grounds. Use the recalled event as an anchor to infer the single canonical capacity value most likely stored in a knowledge base. If no event-specific anchor is remembered, abstain. Return strict JSON only as {"ObjectEntities":["integer"]}; no commas, units, ranges, prose, or alternative numbers.')
   messages=[{'role':'system','content':system},{'role':'user','content':f'Exact venue: {r["SubjectEntity"]}\nResolve relation: hasCapacity'}]
   out.append({'request_id':f'capacity-attendance-{i:03d}-{j:02d}-{view}','row_index':i,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'hasCapacity','variant':view,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':2048,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'record-attendance/event-anchored capacity reconstruction on released train only','rows':len(rows),'views':list(VIEWS),'requests':len(out),'prospective_policies':['each view standalone','support>=2 consensus'],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
