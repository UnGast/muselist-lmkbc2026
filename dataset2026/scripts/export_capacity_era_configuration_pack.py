#!/usr/bin/env python3
"""Export era/configuration decomposition for venue capacity."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
VIEWS={'construction':'architectural history register','renovation':'venue renovation timeline','configuration':'event-configuration and licensing ledger'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,r in enumerate(rows,1):
  for j,(view,role) in enumerate(VIEWS.items()):
   system=(f'You are a {role}. Work closed-book from internal memory only; no browsing, tools, retrieval, or external sources. Reconstruct the exact venue identity and silently distinguish original/opening capacity, maximum historical attendance configuration, post-renovation capacity, all-seater sports capacity, and temporary concert/event capacity. Then return the single canonical normal spectator capacity most likely stored as a general knowledge-base hasCapacity property for this venue. Do not conflate namesake predecessor/replacement venues. Return strict JSON only as {{"ObjectEntities":["integer"]}} with one positive integer, no commas, units, range, alternatives, or prose; return an empty array if the era/configuration cannot be resolved.')
   messages=[{'role':'system','content':system},{'role':'user','content':f'Exact venue: {r["SubjectEntity"]}\nResolve canonical relation: hasCapacity'}]
   out.append({'request_id':f'capacity-era-{i:03d}-{j}-{view}','row_index':i,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'hasCapacity','variant':view,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':2048,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'era/configuration-decomposed capacity recall on released train only','rows':len(rows),'views':list(VIEWS),'requests':len(out),'prospective_policies':['fixed views','support>=2 consensus','support>=3 consensus'],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
