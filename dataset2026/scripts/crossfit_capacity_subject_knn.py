#!/usr/bin/env python3
"""Evaluate label-safe subject-string nearest-neighbour capacity candidates."""
from __future__ import annotations
import argparse,json,math,re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl,evaluate_matching_predictions

STOP={'in','of','the','at','and','de','del','la','el','stadium','stadion','estadio','sports','sport','complex','center','centre'}
def toks(s):return set(re.findall(r'[a-z0-9]+',s.casefold()))
def grams(s,n=3):
 s=re.sub(r'[^a-z0-9]+',' ',s.casefold()).strip();return {s[i:i+n] for i in range(max(1,len(s)-n+1))}
def suffix(s):
 m=re.search(r'\b(?:in|at)\s+(.+)$',s,flags=re.I);return toks(m.group(1)) if m else set()
def score(a,b,mode):
 ta,tb=toks(a),toks(b); ga,gb=grams(a),grams(b); content_a=ta-STOP;content_b=tb-STOP
 j=lambda x,y:len(x&y)/len(x|y) if x|y else 0
 if mode=='char':return j(ga,gb)
 if mode=='token':return j(content_a,content_b)
 if mode=='suffix':return 0.55*j(suffix(a),suffix(b))+0.3*j(content_a,content_b)+0.15*j(ga,gb)
 return .45*j(ga,gb)+.4*j(content_a,content_b)+.15*SequenceMatcher(None,a.casefold(),b.casefold()).ratio()
def main():
 p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();rows=[r for r in read_jsonl(a.train) if r.get('Relation')=='hasCapacity'];a.output_dir.mkdir(parents=True,exist_ok=True);policies={}
 for mode in ['char','token','suffix','hybrid']:
  for k in [1,2,3,5,8,10,15,20]:
   preds=[]
   for i,r in enumerate(rows):
    neighbors=sorted(((score(r['SubjectEntity'],q['SubjectEntity'],mode),j,q) for j,q in enumerate(rows) if i!=j),key=lambda x:(-x[0],x[1]))[:k]
    vals=[]
    for _,_,q in neighbors:
     for v in q.get('ObjectEntities',[]):
      if v not in vals:vals.append(str(v))
    preds.append({'SubjectEntity':r['SubjectEntity'],'Relation':'hasCapacity','ObjectEntities':vals})
   result=evaluate_matching_predictions(preds,rows)['hasCapacity'];name=f'{mode}_k{k}';path=a.output_dir/f'{name}.predictions.jsonl';write_jsonl(path,preds);policies[name]={'macro_f1':result['macro-f1'],'macro_precision':result['macro-p'],'macro_recall':result['macro-r'],'avg_predictions':result['avg. #preds'],'path':str(path)}
 report={'train':str(a.train),'rows':len(rows),'policies':dict(sorted(policies.items(),key=lambda x:-x[1]['macro_f1']))};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'best':next(iter(report['policies'].items())),'report':str(a.output_dir/'report.json')},indent=2))
if __name__=='__main__':main()
