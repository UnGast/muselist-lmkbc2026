#!/usr/bin/env python3
"""Cross-fit a value-level death-city ranker over base and stochastic samples."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from lmkbc_utils import canonical_objects,evaluate_predictions,normalize_string,read_jsonl,write_jsonl
REL='personHasCityOfDeath'
def key(r):return (r['SubjectEntity'],r['Relation'])
def load(p):return {key(r):canonical_objects(r) for r in read_jsonl(p) if r['Relation']==REL}
def sig(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def fit(X,y,l2,steps=2000):
 mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1;Z=(X-mu)/sd;w=np.zeros(Z.shape[1]);b=0.;lr=.08
 for i in range(steps):q=sig(Z@w+b);w-=lr*((Z.T@(q-y))/len(y)+l2*w);b-=lr*np.mean(q-y);lr*=.9993
 return mu,sd,w,b
def pool(maps,k):
 d={}
 for s,m in maps.items():
  for v in m.get(k,[]):
   n=normalize_string(v)
   if n:d.setdefault(n,{'v':v,'src':set()})['src'].add(s)
 return d
def feat(n,d):
 src=d['src'];return np.array([*[float(s in src) for s in SOURCES],len(src)/len(SOURCES),float('base' in src),len(n)/30,float(' ' in n),float('-' in n)])
def make_data(maps,gold):
 gm=load(gold);out=[]
 for k in sorted(set().union(*(set(m) for m in maps.values()))):
  gs={normalize_string(v) for v in gm.get(k,[])}
  for n,d in pool(maps,k).items():out.append((k,n,d,feat(n,d),float(n in gs)))
 return out
def pred(input_path,maps,model,t,topk):
 mu,sd,w,b=model;out=[]
 for r in read_jsonl(input_path):
  if r['Relation']!=REL:continue
  vals=[]
  for n,d in pool(maps,key(r)).items():
   s=float(sig(((feat(n,d)-mu)/sd)@w+b))
   if s>=t:vals.append((s,d['v']))
  vals.sort(key=lambda x:(-x[0],normalize_string(x[1])));out.append({'SubjectEntity':r['SubjectEntity'],'Relation':REL,'ObjectEntities':[v for _,v in vals[:topk]]})
 return out
def main():
 global SOURCES
 p=argparse.ArgumentParser();p.add_argument('--train-gold',type=Path,required=True);p.add_argument('--target-input',type=Path,required=True);p.add_argument('--target-gold',type=Path,required=True);p.add_argument('--source',action='append',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True);spec={}
 for x in a.source:
  n,z=x.split('=',1);tr,ta=z.split('::',1);spec[n]=(Path(tr),Path(ta))
 SOURCES=sorted(spec);tm={s:load(p[0]) for s,p in spec.items()};vam={s:load(p[1]) for s,p in spec.items()};data=make_data(tm,a.train_gold);subs=sorted({x[0] for x in data});gold=read_jsonl(a.train_gold);runs=[]
 for l2 in (.001,.01,.1,1.):
  scored=[]
  for h in subs:
   tr=[x for x in data if x[0]!=h];te=[x for x in data if x[0]==h];m=fit(np.stack([x[3] for x in tr]),np.array([x[4] for x in tr]),l2)
   for x in te:scored.append((x,float(sig(((x[3]-m[0])/m[1])@m[2]+m[3]))))
  for t in np.linspace(.05,.95,37):
   for topk in (1,2):
    by={k:[] for k in subs}
    for x,s in scored:
     if s>=t:by[x[0]].append((s,x[2]['v']))
    pr=[{'SubjectEntity':k[0],'Relation':REL,'ObjectEntities':[v for _,v in sorted(by[k],key=lambda z:-z[0])[:topk]]} for k in subs];q=evaluate_predictions(pr,gold)[REL];runs.append({'l2':l2,'threshold':float(t),'topk':topk,'f1':q['macro-f1'],'precision':q['macro-p'],'recall':q['macro-r']})
 runs.sort(key=lambda x:(-x['f1'],-x['precision'],-x['recall'],x['topk'],x['l2'],x['threshold']));win=runs[0];m=fit(np.stack([x[3] for x in data]),np.array([x[4] for x in data]),win['l2']);out=pred(a.target_input,vam,m,win['threshold'],win['topk']);op=a.output_dir/'death.predictions.jsonl';write_jsonl(op,out);q=evaluate_predictions(out,read_jsonl(a.target_gold))[REL];report={'winner':win,'target_score':q,'sources':{s:[str(x) for x in spec[s]] for s in SOURCES},'runs':runs,'output':str(op)};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'winner':win,'target_score':q,'output':str(op)},indent=2))
if __name__=='__main__':main()
