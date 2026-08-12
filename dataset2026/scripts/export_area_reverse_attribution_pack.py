#!/usr/bin/env python3
"""Export reverse numeric-to-entity attribution for conflicting area values."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=[];rows=[r for r in read_jsonl(a.audit) if r.get('disagrees')]
 for i,r in enumerate(rows,1):
  vals=[str(r['base'][0]),str(r['winner'])]
  for ci,value in enumerate(vals):
   for j,role in enumerate(('gazetteer reverse-index editor','island and lake statistics archivist')):
    system=(f'You are a {role}. Reverse-resolve a square-kilometre figure to the exact geographic entity whose canonical area it denotes. Work closed-book from internal memory only; no browsing, tools, retrieval, or calculations from labels. The target name is supplied only to test identity alignment. Return strict JSON only as {{"belongs_to_target":true}} or {{"belongs_to_target":false}}. Use true only when this exact numeric figure is specifically associated with the exact target and its correct scope/convention; reject figures belonging to a namesake, enclosing region, island group, drainage basin, water area, or alternate convention.')
    messages=[{'role':'system','content':system},{'role':'user','content':f'Target geographic entity: {r["SubjectEntity"]}\nArea fingerprint: {value} km²\nDoes this exact figure belong to the target?'}]
    out.append({'request_id':f'area-reverse-{i:03d}-{ci}-{j}','row_index':i,'sample_index':j,'candidate_index':ci,'candidate':value,'SubjectEntity':r['SubjectEntity'],'Relation':'hasArea','variant':f'candidate{ci}','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':1536,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'train-only reverse numeric-to-entity attribution for area conflicts','conflicts':len(rows),'requests':len(out),'prospective_policy':'switch to geometry only if both reverse views accept geometry and fewer views accept base','output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
