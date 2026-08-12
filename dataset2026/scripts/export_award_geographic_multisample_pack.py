#!/usr/bin/env python3
"""Export three stochastic samples for each proven coarse geographic award shard."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import read_jsonl, write_jsonl
from export_award_geographic_partition_pack import PARTITIONS

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--samples',type=int,default=3);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,r in enumerate(rows,1):
  for part_index,(part,scope) in enumerate(PARTITIONS.items()):
   for sample in range(a.samples):
    system=('You are an independent international award-roster archivist performing one stochastic closed-book reconstruction from internal pretrained memory only; no browsing, retrieval, tools, or external facts. Work only inside the stated broad geographic shard. Include direct recipients whose citizenship, origin, institutional representation, or team identity belongs there. Exclude nominees, presenters, jurors, related-award recipients, and merely plausible famous people. Unclear regional cases belong only in the stateless/multinational shard. Return strict JSON only as {"ObjectEntities":["recipient"]}. Empty is valid.')
    user=f'Exact award or honor: {r["SubjectEntity"]}\nBroad geographic shard: {scope}\nIndependent reconstruction sample: {sample+1}\nRecall every specifically remembered direct recipient in this shard across the award history.';messages=[{'role':'system','content':system},{'role':'user','content':user}]
    out.append({'request_id':f'award-geomulti-{i:03d}-{part_index}-{part}-s{sample+1}','row_index':i,'sample_index':part_index*a.samples+sample,'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','variant':part,'shard':part,'within_shard_sample':sample,'model':a.model,'temperature':0.7,'max_tokens':8192,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'released-train-only three-sample coarse geographic award recall','subjects':len(rows),'shards':PARTITIONS,'samples_per_shard':a.samples,'requests':len(out),'temperature':0.7,'prospective_policies':['union all samples and shards with active-style base','within-shard support>=2 then union shards with base','global support>=2 then union with base'],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
