#!/usr/bin/env python3
"""Export capacity inference from a leakage-safe released-train calibration atlas."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl

ROUTES={
 'analogue_estimator':"Select the most semantically comparable reference venues by venue type, country/region, institutional level, era, and scale. Estimate one exact capacity from those analogues.",
 'catalogue_completion':"Treat the reference pairs as rows from one venue catalogue. Infer the missing row using the catalogue's naming and capacity conventions.",
 'distribution_rank':"Place the target at an appropriate rank in the reference capacity distribution after matching its venue class and locale, then return the implied exact integer.",
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--model',default='meta/muse-glimmer-30b');p.add_argument('--leave-one-out',action='store_true');a=p.parse_args()
 train=[r for r in read_jsonl(a.train) if r.get('Relation')=='hasCapacity']; targets=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'];targets=targets[:a.limit] if a.limit else targets;out=[]
 for i,row in enumerate(targets,1):
  subject=str(row['SubjectEntity']); refs=[r for r in train if not(a.leave_one_out and r['SubjectEntity']==subject)]
  atlas='\n'.join(f"- {r['SubjectEntity']} => {r['ObjectEntities'][0] if r.get('ObjectEntities') else 'unknown'}" for r in refs)
  for j,(route,instruction) in enumerate(ROUTES.items()):
   system=("Use only the supplied released-training calibration atlas plus general internal reasoning; no browsing, tools, search, or external facts. "
    "The target venue is not in the atlas. Infer its official maximum spectator capacity. Do not copy a reference merely because its name is similar. Return JSON only as {\"ObjectEntities\":[\"integer\"]} with exactly one positive integer.")
   user=f"Released-training venue capacity atlas:\n{atlas}\n\nTarget venue: {subject}\nRelation: hasCapacity\nMethod: {instruction}"
   out.append({'request_id':f'capacity-atlas-{i:03d}-{j:02d}-{route}','row_index':i,'sample_index':j,'SubjectEntity':subject,'Relation':'hasCapacity','route':route,'reference_count':len(refs),'model':a.model,'temperature':0.0,'max_tokens':2048,'prompt_sha256':hashlib.sha256((system+'\n'+user).encode()).hexdigest(),'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);m={'purpose':'Leakage-safe released-train capacity calibration-atlas gate','input':str(a.input),'train':str(a.train),'leave_one_out':a.leave_one_out,'output':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'subjects':len(targets),'requests':len(out),'routes':list(ROUTES),'model':a.model};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
