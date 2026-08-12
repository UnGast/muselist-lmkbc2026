#!/usr/bin/env python3
"""Evaluate edition-witness rejection only on assessed active award candidates."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,normalize_string,read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);base=[r for r in read_jsonl(a.base) if r.get('Relation')=='awardWonBy'];aud={(r['SubjectEntity'],normalize_string(r['candidate'])):r for r in read_jsonl(a.audit)};rep={'base':evaluate_matching_predictions(base,read_jsonl(a.gold))['awardWonBy'],'policies':{}}
 for minimum in (1,2,3):
  out=[];removed=[]
  for r in base:
   keep=[]
   for v in canonical_objects(r):
    x=aud.get((r['SubjectEntity'],normalize_string(v)))
    if x is not None and int(x.get('support',0))<minimum:removed.append({'SubjectEntity':r['SubjectEntity'],'candidate':v,'support':x.get('support',0),'truth':x.get('truth')})
    else:keep.append(v)
   out.append({'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','ObjectEntities':keep})
  path=a.output_dir/f'keep_support{minimum}.predictions.jsonl';write_jsonl(path,out);write_jsonl(a.output_dir/f'keep_support{minimum}.removed.jsonl',removed);rep['policies'][str(minimum)]={'score':evaluate_matching_predictions(out,read_jsonl(a.gold))['awardWonBy'],'removed':len(removed),'predictions':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 (a.output_dir/'report.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
