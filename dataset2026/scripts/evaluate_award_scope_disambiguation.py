#!/usr/bin/env python3
"""Evaluate fixed support filters for exact-scope award checks."""
from __future__ import annotations
import argparse,hashlib,json,re
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,normalize_string,read_jsonl,write_jsonl
def verdict(t):
 m=re.search(r'\b(exact|confusable|unknown)\b',t.lower());return m.group(1) if m else 'unknown'
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--alternate',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 votes=defaultdict(dict)
 for r in read_jsonl(a.responses):votes[(r['SubjectEntity'],normalize_string(r['candidate']))][r['view']]=verdict(raw_content(r))
 base=list(read_jsonl(a.base));alt={r['SubjectEntity']:r for r in read_jsonl(a.alternate) if r.get('Relation')=='awardWonBy'};gold=list(read_jsonl(a.gold));policies={}
 for minimum in (1,2,3):
  out=[]
  for r in base:
   copy=dict(r)
   if r.get('Relation')=='awardWonBy':
    current=canonical_objects(r);seen={normalize_string(v) for v in current};adds=[]
    for v in canonical_objects(alt.get(r['SubjectEntity'],{})):
     n=normalize_string(v)
     if n in seen:continue
     vs=votes.get((r['SubjectEntity'],n),{})
     if sum(x=='exact' for x in vs.values())>=minimum and not (minimum>=2 and sum(x=='confusable' for x in vs.values())>=2):adds.append(v)
    copy['ObjectEntities']=current+adds
   out.append(copy)
  path=a.output_dir/f'exact_support_{minimum}_union.predictions.jsonl';write_jsonl(path,out);s=evaluate_matching_predictions(out,gold)['awardWonBy'];policies[f'exact_support_{minimum}']={'macro_f1':s['macro-f1'],'macro_precision':s['macro-p'],'macro_recall':s['macro-r'],'predictions':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 report={'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'pairs':len(votes),'policies':policies};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
