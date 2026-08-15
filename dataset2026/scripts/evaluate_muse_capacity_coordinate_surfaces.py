#!/usr/bin/env python3
"""Evaluate coordinate registry surfaces and fixed agreement policies."""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,normalize_string,parse_object_list,read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--surfaces',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--gold',type=Path);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);vals=defaultdict(dict)
 for path in (a.original,a.surfaces):
  for r in read_jsonl(path):
   parsed=parse_object_list(raw_content(r));vals[r['SubjectEntity']][r['variant']]=parsed[:1]
 base=list(read_jsonl(a.base));gold=list(read_jsonl(a.gold)) if a.gold else None;report={'policies':{}}
 for policy in ('original','map_linked_infobox','geocoded_facility_register','support2','support1_union'):
  out=[]
  for r in base:
   c=dict(r);d=vals.get(r['SubjectEntity'],{});choices=[]
   if policy in d:choices=d[policy]
   elif policy=='support2':
    allv=[x for v in d.values() for x in v];counts=Counter(normalize_string(x) for x in allv);choices=[x for x in allv if counts[normalize_string(x)]>=2][:1]
   elif policy=='support1_union':
    choices=[];seen=set()
    for v in d.values():
     for x in v:
      n=normalize_string(x)
      if n and n not in seen:seen.add(n);choices.append(x)
   if choices:c['ObjectEntities']=choices
   out.append(c)
  path=a.output_dir/f'{policy}.predictions.jsonl';write_jsonl(path,out);entry={'predictions':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
  if gold is not None:
   s=evaluate_matching_predictions(out,gold)['hasCapacity'];entry.update({'f1':s['macro-f1'],'precision':s['macro-p'],'recall':s['macro-r']})
  report['policies'][policy]=entry
 report['original_responses_sha256']=hashlib.sha256(a.original.read_bytes()).hexdigest();report['surface_responses_sha256']=hashlib.sha256(a.surfaces.read_bytes()).hexdigest();(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
