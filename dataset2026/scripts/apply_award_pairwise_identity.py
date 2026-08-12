#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,load_official_evaluator,read_jsonl,write_jsonl
def same(raw):
 try:v=json.loads(raw)
 except json.JSONDecodeError:
  m=re.search(r'\{.*\}',raw,re.S)
  if not m:return False
  try:v=json.loads(m.group())
  except json.JSONDecodeError:return False
 return isinstance(v,dict) and v.get('same_entity') is True
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--responses',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--minimum',type=int,default=2);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);votes=defaultdict(Counter)
 for r in read_jsonl(a.responses):
  if same(str(r.get('raw',''))):votes[r['SubjectEntity']][(r['index_a'],r['index_b'])]+=1
 base=[r for r in read_jsonl(a.base) if r.get('Relation')=='awardWonBy'];out=[];changes=[]
 for row in base:
  vals=canonical_objects(row);parent=list(range(len(vals)))
  def find(x):
   while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
   return x
  def union(x,y):
   x,y=find(x),find(y)
   if x!=y:parent[y]=x
  accepted=[]
  for pair,n in votes[row['SubjectEntity']].items():
   if n>=a.minimum:union(*pair);accepted.append({'indices':list(pair),'support':n})
  keep=[];seen=set();removed=[]
  for i,v in enumerate(vals):
   root=find(i)
   if root in seen:removed.append(v)
   else:seen.add(root);keep.append(v)
  out.append({'SubjectEntity':row['SubjectEntity'],'Relation':'awardWonBy','ObjectEntities':keep})
  if removed:changes.append({'SubjectEntity':row['SubjectEntity'],'accepted_pairs':accepted,'removed':removed})
 pred=a.output_dir/'predictions.jsonl';write_jsonl(pred,out);write_jsonl(a.output_dir/'changes.jsonl',changes);gold=[r for r in read_jsonl(a.gold) if r.get('Relation')=='awardWonBy'];b=evaluate_matching_predictions(base,gold)['awardWonBy'];s=evaluate_matching_predictions(out,gold)['awardWonBy'];ev=load_official_evaluator();gb={r['SubjectEntity']:r for r in gold};d=[]
 for x,y in zip(base,out):
  truth=gb[x['SubjectEntity']];xf=ev.evaluate_per_sr_pair([x],[truth],ev.RELATION_TYPE)[0]['f1'];yf=ev.evaluate_per_sr_pair([y],[truth],ev.RELATION_TYPE)[0]['f1'];d.append({'SubjectEntity':x['SubjectEntity'],'delta':yf-xf})
 report={'base':b,'selected':s,'changed_rows':len(changes),'removed':sum(len(x['removed']) for x in changes),'per_subject_deltas':d,'passes':s['macro-f1']>b['macro-f1'] and all(x['delta']>=0 for x in d),'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'predictions_sha256':hashlib.sha256(pred.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
