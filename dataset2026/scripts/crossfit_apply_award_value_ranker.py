#!/usr/bin/env python3
"""LOAO value classifier over paired train/target award prediction sources."""
from __future__ import annotations
import argparse,json,re
from pathlib import Path
import numpy as np
from lmkbc_utils import canonical_objects,evaluate_predictions,normalize_string,read_jsonl,write_jsonl
REL='awardWonBy'
def key(r):return (r['SubjectEntity'],r['Relation'])
def load(p):return {key(r):canonical_objects(r) for r in read_jsonl(p) if r['Relation']==REL}
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def fit(X,y,l2,steps=3000):
 mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1;Z=(X-mu)/sd;w=np.zeros(Z.shape[1]);b=0.;lr=.08
 for i in range(steps):
  q=sigmoid(Z@w+b);w-=lr*((Z.T@(q-y))/len(y)+l2*w);b-=lr*np.mean(q-y);lr*=.9995
 return mu,sd,w,b
def features(name,sources,n):
 toks=name.split();return [1.0 if s in sources else 0.0 for s in SOURCES]+[len(sources)/len(SOURCES),len(toks)/8,min(len(name),80)/80,float(',' in name),float(any(ch.isdigit() for ch in name)),float(len(toks)<=1),float(n==name.casefold())]
def pool(maps,k):
 d={}
 for s,m in maps.items():
  for v in m.get(k,[]):
   n=normalize_string(v)
   if n:d.setdefault(n,{'surface':v,'sources':set()})['sources'].add(s)
 return d
def rows_for(maps,gold=None):
 rows=[]
 keys=sorted(set().union(*(set(m) for m in maps.values())))
 gm=load(gold) if gold else {}
 for k in keys:
  gs={normalize_string(v) for v in gm.get(k,[])}
  for n,d in pool(maps,k).items():rows.append((k,n,d,np.array(features(n,d['sources'],n)),float(n in gs)))
 return rows
def predict_rows(input_path,maps,model,threshold):
 mu,sd,w,b=model;out=[]
 for r in read_jsonl(input_path):
  if r['Relation']!=REL:continue
  p=pool(maps,key(r)); vals=[]
  for n,d in p.items():
   score=float(sigmoid(((np.array(features(n,d['sources'],n))-mu)/sd)@w+b))
   if score>=threshold:vals.append((score,d['surface']))
  vals.sort(key=lambda x:(-x[0],normalize_string(x[1])));out.append({'SubjectEntity':r['SubjectEntity'],'Relation':REL,'ObjectEntities':[v for _,v in vals]})
 return out
def main():
 global SOURCES
 p=argparse.ArgumentParser();p.add_argument('--train-gold',type=Path,required=True);p.add_argument('--target-input',type=Path,required=True);p.add_argument('--target-gold',type=Path,required=True);p.add_argument('--source',action='append',required=True,help='name=train_path::target_path');p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 specs={};
 for x in a.source:
  name,paths=x.split('=',1);tr,ta=paths.split('::',1);specs[name]=(Path(tr),Path(ta))
 SOURCES=sorted(specs);tm={s:load(x[0]) for s,x in specs.items()};vam={s:load(x[1]) for s,x in specs.items()};data=rows_for(tm,a.train_gold);subjects=sorted({x[0] for x in data});gold=read_jsonl(a.train_gold);results=[]
 for l2 in (.001,.01,.1,1.):
  scored=[]
  for hold in subjects:
   tr=[x for x in data if x[0]!=hold];te=[x for x in data if x[0]==hold];model=fit(np.stack([x[3] for x in tr]),np.array([x[4] for x in tr]),l2)
   for x in te:scored.append((x,float(sigmoid(((x[3]-model[0])/model[1])@model[2]+model[3]))))
  for threshold in np.linspace(.05,.95,37):
   by={k:[] for k in subjects}
   for x,s in scored:
    if s>=threshold:by[x[0]].append((s,x[2]['surface']))
   pred=[{'SubjectEntity':k[0],'Relation':REL,'ObjectEntities':[v for _,v in sorted(by[k],key=lambda z:-z[0])]} for k in subjects];m=evaluate_predictions(pred,gold)[REL];results.append({'l2':l2,'threshold':float(threshold),'f1':m['macro-f1'],'precision':m['macro-p'],'recall':m['macro-r']})
 results.sort(key=lambda x:(-x['f1'],-x['precision'],-x['recall'],x['l2'],x['threshold']));win=results[0];X=np.stack([x[3] for x in data]);y=np.array([x[4] for x in data]);model=fit(X,y,win['l2']);out=predict_rows(a.target_input,vam,model,win['threshold']);op=a.output_dir/'award.predictions.jsonl';write_jsonl(op,out);ts=evaluate_predictions(out,read_jsonl(a.target_gold))[REL];report={'winner':win,'oof_runs':results,'sources':{s:[str(x) for x in specs[s]] for s in SOURCES},'train_candidates':len(data),'target_score':ts,'output':str(op)};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'winner':win,'target_score':ts,'output':str(op)},indent=2))
if __name__=='__main__':main()
