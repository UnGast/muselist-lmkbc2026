#!/usr/bin/env python3
"""Export indirect civil-record/probate jurisdiction probes for death city."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import read_jsonl, write_jsonl

VIEWS = {
 "probate": "Reconstruct the probate, estate-administration, or succession jurisdiction associated with the death, then resolve the actual death municipality; do not equate probate jurisdiction with death place unless specifically supported.",
 "civil_registry": "Reconstruct the civil death-registration district, vital-record locality, or authority-file death-place field, then return its canonical municipality.",
 "consular_record": "Reconstruct any consular, repatriation, overseas-death, or national biographical register trail, carefully separating nationality, residence, burial, and registration from the actual city of death.",
}

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='personHasCityOfDeath'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  for j,(view,route) in enumerate(VIEWS.items()):
   system=("You are a senior civil-record and authority-control researcher. Work closed-book from internal memory only; no browsing, retrieval, tools, or external sources. "+route+" Use this indirect record surface as a memory key, not as permission to guess. Return strict JSON only as {\"ObjectEntities\":[\"city\"]}; use an empty array unless the municipality is specifically supported. Never return a country, region, institution, cemetery, or merely associated residence.")
   messages=[{'role':'system','content':system},{'role':'user','content':f'Person: {r["SubjectEntity"]}\nResolve: city where the person died'}]
   out.append({'request_id':f'death-civil-{i:03d}-{j:02d}-{view}','row_index':i,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'personHasCityOfDeath','variant':view,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':2048,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);manifest={'purpose':'new civil-record/probate/consular indirect death-city signal; released train only','rows':len(rows),'views':list(VIEWS),'requests':len(out),'prospective_policies':['each view standalone','support>=2 consensus'],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
