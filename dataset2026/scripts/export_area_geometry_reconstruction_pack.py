#!/usr/bin/env python3
"""Export geometry-first area reconstruction prompts."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
VIEWS={
 'bounding_box':'physical geographer specializing in map extents',
 'shoreline_shape':'island and territorial cartographer',
 'survey_ledger':'national gazetteer and land-survey editor',
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasArea'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,r in enumerate(rows,1):
  for j,(view,role) in enumerate(VIEWS.items()):
   system=(f'You are a {role}. Work closed-book from internal memory only; no browsing, retrieval, tools, or external sources. Do not begin with a direct area guess. First silently reconstruct the exact entity identity, geographic extent, approximate length/width or administrative boundary, and land-versus-total-area convention. Use geometry or survey-memory to derive or recover the canonical square-kilometre value most likely stored in a knowledge base. Distinguish namesakes and do not substitute a country, municipality, lake, island group, or enclosing region. Return strict JSON only as {{"ObjectEntities":["number"]}} with one positive square-kilometre value, no units, commas, range, alternatives, or prose; abstain with an empty array when identity or extent is uncertain.')
   messages=[{'role':'system','content':system},{'role':'user','content':f'Exact geographic entity: {r["SubjectEntity"]}\nResolve relation: hasArea (square kilometres)'}]
   out.append({'request_id':f'area-geometry-{i:03d}-{j:02d}-{view}','row_index':i,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'hasArea','variant':view,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':2048,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'geometry-first area reconstruction on released train only','rows':len(rows),'views':list(VIEWS),'requests':len(out),'prospective_policies':['each view standalone','numeric median','exact support>=2'],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
