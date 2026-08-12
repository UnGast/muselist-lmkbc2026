#!/usr/bin/env python3
"""Export award rosters partitioned by recipient gender/entity type."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import read_jsonl, write_jsonl
SHARDS={
 'women':'women and female-identifying individual recipients',
 'men':'men and male-identifying individual recipients',
 'organizations_collectives':'organizations, institutions, movements, teams, bands, publications, unnamed collectives, joint groups, and non-person recipients',
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,r in enumerate(rows,1):
  for j,(shard,scope) in enumerate(SHARDS.items()):
   system=('You are a closed-book award-roster archivist. Recover direct recipients of the exact named award from internal pretrained memory only; no browsing, retrieval, tools, or external facts. This call covers exactly one recipient-type shard. Include only specifically remembered direct recipients in that shard. Exclude nominees, presenters, jurors, related-award recipients, aliases of already listed recipients within this response, and plausible famous people. Return strict JSON only as {"ObjectEntities":["recipient"]}. Empty is valid.')
   user=f'Exact award or honor: {r["SubjectEntity"]}\nRecipient-type shard: {scope}\nReconstruct every specifically remembered direct recipient in this shard across the complete award history.';messages=[{'role':'system','content':system},{'role':'user','content':user}]
   out.append({'request_id':f'award-type-{i:03d}-{j}-{shard}','row_index':i,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','variant':shard,'model':a.model,'temperature':0.0,'max_tokens':8192,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'released-train-only recipient gender/entity-type award partition','subjects':len(rows),'shards':SHARDS,'requests':len(out),'prospective_policies':['three-shard min-count-1 standalone union','union with active-style award prediction','fallback on active-style empty'],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
