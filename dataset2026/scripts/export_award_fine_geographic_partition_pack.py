#!/usr/bin/env python3
"""Export fine-grained geographic award-roster memory shards."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import read_jsonl, write_jsonl

PARTITIONS = {
 "north_west_europe":"Northern and Western Europe (including the UK, Ireland, Nordics, Benelux, France, Germany, Austria, and Switzerland)",
 "south_east_europe":"Southern and Eastern Europe, the Balkans, Russia, Ukraine, the Caucasus, and transcontinental European identities",
 "north_america":"the United States and Canada",
 "latin_america_caribbean":"Mexico, Central America, South America, and the Caribbean",
 "east_southeast_oceania":"East Asia, Southeast Asia, Australia, New Zealand, and Pacific islands",
 "south_central_west_asia":"South Asia, Central Asia, the Middle East, and Asian transcontinental identities",
 "africa":"North, West, Central, East, and Southern Africa",
 "multinational_stateless":"multinational organizations, teams without one national identity, stateless recipients, and recipients not safely assignable to another shard",
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,r in enumerate(rows,1):
  for j,(part,scope) in enumerate(PARTITIONS.items()):
   system=('You are a closed-book international award-roster archivist. Recover direct recipients of the exact named award from internal pretrained memory only; no browsing, retrieval, tools, or external facts. This is one narrow geographic shard. Include a recipient only when their citizenship, origin, institutional representation, or team identity belongs in this exact shard. Exclude nominees, presenters, jurors, related-award recipients, and plausible famous people. Do not duplicate uncertain cross-region recipients; reserve unclear cases for the multinational/stateless shard. Return strict JSON only as {"ObjectEntities":["recipient"]}. Empty is valid.')
   user=f'Exact award or honor: {r["SubjectEntity"]}\nNarrow geographic shard: {scope}\nReconstruct every specifically remembered direct recipient in this shard across the award history.';messages=[{'role':'system','content':system},{'role':'user','content':user}]
   out.append({'request_id':f'award-finegeo-{i:03d}-{j}-{part}','row_index':i,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','variant':part,'model':a.model,'temperature':0.0,'max_tokens':8192,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'released-train-only fine geographic award memory partition','subjects':len(rows),'partitions':PARTITIONS,'requests':len(out),'prospective_policies':['eight-shard min-count-1 union standalone','union with preserved active-style award predictions','fallback on active-style empty'],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
