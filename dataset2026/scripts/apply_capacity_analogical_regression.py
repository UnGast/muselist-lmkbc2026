#!/usr/bin/env python3
"""Apply the frozen character-TFIDF capacity analogical fallback."""
from __future__ import annotations
import argparse,json,math,re
from collections import Counter
from pathlib import Path
import numpy as np
from lmkbc_utils import canonical_objects,read_jsonl,write_jsonl

def number(v):
 try:return float(str(v).replace(',',''))
 except:return 0.0
def grams(text):
 clean=' '+re.sub(r'[^a-z0-9]+',' ',text.casefold()).strip()+' ';result=Counter();compact=re.sub(r'\s+',' ',clean)
 for size in (3,4,5):result.update(compact[i:i+size] for i in range(len(compact)-size+1))
 return result
def matrix(train_subjects,target_subjects):
 subjects=train_subjects+target_subjects;docs=[grams(s) for s in subjects];df=Counter(k for d in docs for k in d);vocab={k:i for i,k in enumerate(sorted(df))};x=np.zeros((len(subjects),len(vocab)))
 # Fit IDF on released train only; target text affects vocabulary allocation but not weights.
 train_docs=docs[:len(train_subjects)];train_df=Counter(k for d in train_docs for k in d)
 for i,d in enumerate(docs):
  for k,c in d.items():
   if k in train_df:x[i,vocab[k]]=(1+math.log(c))*math.log((1+len(train_docs))/(1+train_df[k]))
 x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12);return x[:len(train_subjects)],x[len(train_subjects):]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--train',type=Path,required=True);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--k',type=int,default=30);ap.add_argument('--grid',type=int,default=1000);a=ap.parse_args()
 train=[]
 for r in read_jsonl(a.train):
  vals=canonical_objects(r)
  if r.get('Relation')=='hasCapacity' and len(vals)==1 and number(vals[0])>0:train.append((str(r['SubjectEntity']),number(vals[0])))
 base=[r for r in read_jsonl(a.base) if r.get('Relation')=='hasCapacity'];targets=[str(r['SubjectEntity']) for r in base];tx,qx=matrix([s for s,_ in train],targets);sim=qx@tx.T;logs=np.log([v for _,v in train]);out=[];changes=[]
 for i,r in enumerate(base):
  old=[str(v) for v in canonical_objects(r)]
  if old:new=old
  else:
   ids=sorted(range(len(train)),key=lambda j:(-sim[i,j],train[j][0]))[:a.k];raw=float(np.exp(np.median(logs[ids])));new=[str(max(a.grid,int(round(raw/a.grid)*a.grid)))]
  out.append({'SubjectEntity':r['SubjectEntity'],'Relation':'hasCapacity','ObjectEntities':new})
  if new!=old:changes.append({'SubjectEntity':r['SubjectEntity'],'old':old,'new':new})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);rp=a.output.with_suffix('.report.json');rp.write_text(json.dumps({'policy':{'text_mode':'char','k':a.k,'aggregator':'log_median','grid':a.grid,'mode':'fallback_empty'},'changed_rows':len(changes),'changes':changes},indent=2)+'\n');print(json.dumps({'rows':len(out),'changed_rows':len(changes),'report':str(rp)},indent=2))
if __name__=='__main__':main()
