#!/usr/bin/env python3
"""Export isolated base-vs-geometry area convention choices."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
VIEWS={
 'gazetteer':'international gazetteer editor',
 'boundary':'administrative-boundary and land-cover specialist',
 'infobox':'knowledge-base numeric-property curator',
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=[];conflicts=[r for r in read_jsonl(a.audit) if r.get('disagrees')]
 for i,r in enumerate(conflicts,1):
  choices=[str(r['base'][0]),str(r['winner'])]
  for j,(view,role) in enumerate(VIEWS.items()):
   system=(f'You are an {role}. Choose which of two supplied square-kilometre values is the canonical hasArea value for the exact named entity. Work closed-book from internal memory only; no browsing, tools, retrieval, calculations from target labels, or outside facts. Resolve identity scope, island-versus-group, lake surface versus drainage basin, land versus total area, sovereignty conventions, rounding, and namesakes. Do not average or invent another value. Return JSON only as {{"choice":0}} or {{"choice":1}}. Use your specifically remembered canonical figure; when uncertain choose the value whose convention best matches a general knowledge-base area property.')
   user=f'Exact entity: {r["SubjectEntity"]}\nCandidate 0: {choices[0]} km²\nCandidate 1: {choices[1]} km²'
   messages=[{'role':'system','content':system},{'role':'user','content':user}]
   out.append({'request_id':f'area-convention-{i:03d}-{j:02d}-{view}','row_index':i,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'hasArea','variant':view,'choices':choices,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':1536,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'train-only isolated convention adjudication for active-vs-geometry area conflicts','conflicts':len(conflicts),'views':list(VIEWS),'requests':len(out),'prospective_policy':'select geometry value iff at least 2 of 3 views choose index 1; otherwise retain base','output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
