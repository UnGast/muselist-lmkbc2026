#!/usr/bin/env python3
"""Reconstruct venue capacity indirectly by summing remembered seating sections."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
VIEWS={
 'stand_schedule':'an official seating plan listing named stands, grandstands, ends, terraces, or tiers and the seat count of each',
 'ticket_inventory':'a ticketing inventory map listing independently saleable seating blocks or zones and their seat allocations',
 'safety_certificate':'a venue safety-certificate schedule listing spectator accommodation areas and permitted counts',
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  for j,(view,cue) in enumerate(VIEWS.items()):
   system=('Use internal pretrained memory only. Do not recall or state a published total venue capacity directly. Instead reconstruct '+cue+'. Return JSON only as {"sections":[{"name":"section","seats":1234}],"sum":1234}. Include mutually exclusive spectator sections only; exclude pitch/floor temporary seating, parking, suites without known seat counts, duplicated subtotals, standing-room conversions, and arithmetic prose. The sum must exactly equal the listed integer seat counts. If no section-level breakdown is specifically remembered, return {"sections":[],"sum":null}. No browsing, tools, guessed equal splits, or direct-capacity answer.')
   user=f'Exact venue: {r["SubjectEntity"]}\nReconstruct the section ledger and arithmetic sum only.';msgs=[{'role':'system','content':system},{'role':'user','content':user}]
   out.append({'request_id':f'capacity-section-sum-{i:03d}-{view}','SubjectEntity':r['SubjectEntity'],'Relation':'hasCapacity','variant':view,'sample_index':j,'model':a.model,'temperature':0.0,'max_tokens':2048,'prompt_sha256':hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest(),'messages':msgs})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'indirect section-level capacity reconstruction on released train','subjects':len(rows),'views':list(VIEWS),'requests':len(out),'prospective_policy':'use a nonnull internally consistent sum only when at least 2 of 3 views return the exact same integer','output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
