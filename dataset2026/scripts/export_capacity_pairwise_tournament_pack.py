#!/usr/bin/env python3
"""Export order-balanced pairwise Muse duels over saved capacity candidates."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import canonical_objects, read_jsonl, write_jsonl

def vals(path):return {r['SubjectEntity']:canonical_objects(r) for r in read_jsonl(path) if r.get('Relation')=='hasCapacity'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--source',type=Path,action='append',default=[]);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--max-candidates',type=int,default=4);a=p.parse_args();subjects=[r['SubjectEntity'] for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'][:a.limit];sources=[vals(a.base),*[vals(x) for x in a.source]];out=[];pools={}
 for i,s in enumerate(subjects,1):
  pool=[]
  for src in sources:
   for v in src.get(s,[]):
    x=str(v).replace(',','').strip()
    if x and x not in pool:pool.append(x)
  pool=pool[:a.max_candidates];pools[s]=pool
  for x in range(len(pool)):
   for y in range(x+1,len(pool)):
    for order,(left,right) in enumerate(((pool[x],pool[y]),(pool[y],pool[x]))):
     system=('You are a venue-data provenance adjudicator working closed-book from internal pretrained memory only. Choose which of exactly two candidate integers is more likely to be the exact maximum published spectator/event capacity for the named venue—the value that would appear in a reliable venue infobox, federation register, or official venue record. Reconstruct the record mentally before choosing. Do not average, estimate, transform, or introduce another number. Return strict JSON only as {"choice":"integer"}; choice must exactly equal one listed candidate.')
     user=f'Venue: {s}\nCandidate A: {left}\nCandidate B: {right}\nWhich exact listed value is the more credible official maximum capacity?';messages=[{'role':'system','content':system},{'role':'user','content':user}]
     out.append({'request_id':f'cap-duel-{i:03d}-{x}-{y}-o{order}','row_index':i,'sample_index':len(out),'SubjectEntity':s,'Relation':'hasCapacity','candidate_left':left,'candidate_right':right,'pair_values':[pool[x],pool[y]],'order':order,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':1024,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'released-train-only order-balanced pairwise capacity tournament','subjects':len(subjects),'pools':pools,'requests':len(out),'max_candidates':a.max_candidates,'prospective_policies':['unanimous-order Copeland then source order','split-order half-point Copeland then source order','order-balanced Borda then source order'],'source_paths':[str(a.base),*[str(x) for x in a.source]],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps({k:m[k] for k in ('subjects','requests','max_candidates','output_sha256')},indent=2))
if __name__=='__main__':main()
