#!/usr/bin/env python3
"""Export geographic award shards with generation-time scope locking."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
SHARDS={
 'europe':'Europe, including Russia and transcontinental European identities',
 'americas':'North America, Central America, South America, and the Caribbean',
 'asia_oceania':'Asia, the Middle East, Australia, New Zealand, and Pacific islands',
 'africa_stateless':'Africa, stateless or multinational entities, and recipients not safely assignable elsewhere',
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',default='meta/muse-glimmer-30b');p.add_argument('--limit',type=int,default=0);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,r in enumerate(rows,1):
  s=str(r['SubjectEntity'])
  for j,(name,shard) in enumerate(SHARDS.items()):
   system=("You are reconstructing an exact award database, closed-book from internal pretrained memory only. Before recalling names, silently lock a scope card containing: the exact issuing organization, official honor title, recipient entity type, time span, and the nearest similarly named awards/categories/orders that must be excluded. If the issuer or exact scope cannot be resolved, return an empty list. Then recover direct recipients only from the assigned geographic shard whose record belongs to that locked scope. Exclude nominees, presenters, jurors, other gender/age/category divisions, predecessor/successor awards, other orders with similar names, and recipients of related honors. Do not infer from fame. Return strict JSON only as {\"ObjectEntities\":[\"recipient\"]}. No scope card or explanation in the output.")
   user=f"Exact honor label: {s}\nGeographic shard: {shard}\nReconstruct the exact-scope direct-recipient ledger for this shard."
   out.append({'request_id':f'award-scope-geo-{i:03d}-{name}','row_index':i,'sample_index':j,'SubjectEntity':s,'Relation':'awardWonBy','variant':name,'model':a.model,'temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);digest=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train scope-locked geographic award recall','subjects':len(rows),'requests':len(out),'variants':list(SHARDS),'output_sha256':digest};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
