#!/usr/bin/env python3
"""Train-select a roster-size gate for geographic award additions."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,read_jsonl,write_jsonl

def rows_for(base_rows, alt, maximum, held=None):
 out=[]
 for r in base_rows:
  c=dict(r)
  if r.get('Relation')=='awardWonBy' and r['SubjectEntity']!=held and len(canonical_objects(r))<=maximum:
   vals=canonical_objects(r);seen=set(vals)
   vals += [v for v in canonical_objects(alt.get(r['SubjectEntity'],{})) if v not in seen]
   c['ObjectEntities']=vals
  out.append(c)
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--alternate',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 base=list(read_jsonl(a.base));gold=list(read_jsonl(a.gold));alt={r['SubjectEntity']:r for r in read_jsonl(a.alternate) if r.get('Relation')=='awardWonBy'}
 awards=[r['SubjectEntity'] for r in base if r.get('Relation')=='awardWonBy'];thresholds=sorted({len(canonical_objects(r)) for r in base if r.get('Relation')=='awardWonBy'}|{0})
 grid=[]
 for t in thresholds:
  s=evaluate_matching_predictions(rows_for(base,alt,t),gold)['awardWonBy'];grid.append({'max_base_roster':t,'f1':s['macro-f1'],'precision':s['macro-p'],'recall':s['macro-r']})
 # Leave-one-award-out: select threshold on the other nine, deterministic ties favor smaller threshold.
 fold=[];crossfit=[]
 for held in awards:
  choices=[]
  for t in thresholds:
   pred=rows_for(base,alt,t,held=held);sc=evaluate_matching_predictions(pred,gold)['awardWonBy'];choices.append((sc['macro-f1'],-t,t))
  chosen=max(choices)[2];fold.append({'held_award':held,'selected_max_base_roster':chosen})
  full=rows_for(base,alt,chosen)
  for r in full:
   if r.get('Relation')=='awardWonBy' and r['SubjectEntity']==held:crossfit.append(r)
 selected=max((x['f1'],-x['max_base_roster'],x['max_base_roster']) for x in grid)[2]
 final=rows_for(base,alt,selected);path=a.output_dir/'selected.predictions.jsonl';write_jsonl(path,final)
 cfscore=evaluate_matching_predictions(crossfit,gold)['awardWonBy'];report={'base':str(a.base),'alternate':str(a.alternate),'base_sha256':hashlib.sha256(a.base.read_bytes()).hexdigest(),'alternate_sha256':hashlib.sha256(a.alternate.read_bytes()).hexdigest(),'threshold_grid':grid,'selected_max_base_roster':selected,'selected_score':next(x for x in grid if x['max_base_roster']==selected),'leave_one_award_out':fold,'crossfit_score':{'f1':cfscore['macro-f1'],'precision':cfscore['macro-p'],'recall':cfscore['macro-r']},'predictions':str(path),'predictions_sha256':hashlib.sha256(path.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
