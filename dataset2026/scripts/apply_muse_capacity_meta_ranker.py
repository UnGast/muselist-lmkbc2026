#!/usr/bin/env python3
"""Fit the frozen Muse capacity meta-ranker on released train and apply to a target split."""
from __future__ import annotations
import argparse,json,math,re
from pathlib import Path
import numpy as np
from import_responses import raw_content
from lmkbc_utils import canonical_objects,read_jsonl,write_jsonl

FIELDS=("sport","level","form","setting","country","era")
SOURCE_NAMES=("alt1","extra","final","largest","plus1","plus2","pluslargest","prior0","prior12","prior20","prior8","self")
def num(v):
 try:return float(str(v).replace(",",""))
 except:return 0.0
def norm(v):
 x=num(v);return format(x,".12g") if x else str(v).strip()
def profile(raw):
 try:d=json.loads(raw)
 except Exception:
  m=re.search(r"\{.*\}",raw,re.S)
  try:d=json.loads(m.group(0)) if m else {}
  except:d={}
 return {k:str(d.get(k) or "unknown").strip().casefold() for k in FIELDS}
def load(path,subjects):return {r["SubjectEntity"]:[norm(v) for v in canonical_objects(r)] for r in read_jsonl(path) if r.get("Relation")=="hasCapacity" and r.get("SubjectEntity") in subjects}
def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-30,30)))
def fit(X,y,l2=.001,steps=2500):
 w=np.zeros(X.shape[1])
 for t in range(steps):
  p=sigmoid(X@w);g=X.T@(p-y)/len(y)+l2*np.r_[0,w[1:]];w-=.4/math.sqrt(1+t/100)*g
 return w
def source_paths(reasoning,choice,prior,split):
 suffix={"train":"oof","validation":"validation","test":"test"}[split]
 return {"final":reasoning/"final_only.predictions.jsonl","alt1":reasoning/"alternative_1_only.predictions.jsonl","largest":reasoning/"largest_mentioned_only.predictions.jsonl","plus1":reasoning/"final_plus_alternative_1.predictions.jsonl","plus2":reasoning/"final_plus_alternative_2.predictions.jsonl","pluslargest":reasoning/"final_plus_largest_alternative.predictions.jsonl","self":choice,"prior0":prior/f"type_min_0.{suffix}.predictions.jsonl","prior8":prior/f"type_min_8.{suffix}.predictions.jsonl","prior12":prior/f"type_min_12.{suffix}.predictions.jsonl","prior20":prior/f"type_min_20.{suffix}.predictions.jsonl"}
def features(subject,value,base,sources,profiles,cats):
 x=num(value);flags=[float(value in sources[n].get(subject,set())) for n in SOURCE_NAMES];support=sum(flags);digits=len(str(int(x))) if x else 0
 continuous=[1.0,math.log10(max(x,1)),digits,float(x%1000==0),float(x%500==0),float(x%100==0),float(value in base.get(subject,set())),support/len(SOURCE_NAMES),float(value in sources["final"].get(subject,set())),float(value in sources["alt1"].get(subject,set())),float(value in sources["largest"].get(subject,set())),float(value in sources["self"].get(subject,set()))]
 vec=continuous+flags+[0.0]*len(cats);offset=len(continuous)+len(flags)
 for k,v in profiles.get(subject,{}).items():
  token=f"{k}={v}"
  if token in cats:vec[offset+cats[token]]=1.0
 return vec,support
def main():
 ap=argparse.ArgumentParser()
 for name in ("train_gold","train_base","train_profiles","train_reasoning_dir","train_self_choice","train_prior_dir","train_extra_source","target_input","target_base","target_profiles","target_reasoning_dir","target_self_choice","target_prior_dir","target_extra_source","output"):ap.add_argument("--"+name.replace("_","-"),type=Path,required=True)
 ap.add_argument("--target-split",choices=("validation","test"),required=True)
 ap.add_argument("--l2",type=float,default=.001)
 ap.add_argument("--mode",choices=("top1","top1_or_base","margin_top","margin_down"),default="top1")
 ap.add_argument("--threshold",type=float,default=.25)
 ap.add_argument("--switch-budget",type=int,default=1)
 a=ap.parse_args()
 train_base_rows=[r for r in read_jsonl(a.train_base) if r["Relation"]=="hasCapacity"];train_subjects={r["SubjectEntity"] for r in train_base_rows};tb={s:vals for s,vals in load(a.train_base,train_subjects).items()};tg={r["SubjectEntity"]:{norm(v) for v in canonical_objects(r)} for r in read_jsonl(a.train_gold) if r["Relation"]=="hasCapacity" and r["SubjectEntity"] in train_subjects};tp={r["SubjectEntity"]:profile(raw_content(r)) for r in read_jsonl(a.train_profiles) if r["SubjectEntity"] in train_subjects};train_paths=source_paths(a.train_reasoning_dir,a.train_self_choice,a.train_prior_dir,"train");train_paths["extra"]=a.train_extra_source;ts={n:load(train_paths[n],train_subjects) for n in SOURCE_NAMES};cat_names=sorted({f"{k}={v}" for p in tp.values() for k,v in p.items()});cats={v:i for i,v in enumerate(cat_names)}
 X=[];y=[]
 for s in sorted(train_subjects):
  cand=set(tb.get(s,set()))
  for src in ts.values():cand|=set(src.get(s,()))
  for v in cand:
   X.append(features(s,v,tb,ts,tp,cats)[0]);y.append(float(v in tg[s]))
 w=fit(np.asarray(X,float),np.asarray(y,float),l2=a.l2)
 target_rows=[r for r in read_jsonl(a.target_input) if r["Relation"]=="hasCapacity"];subjects={r["SubjectEntity"] for r in target_rows};bb=load(a.target_base,subjects);pp={r["SubjectEntity"]:profile(raw_content(r)) for r in read_jsonl(a.target_profiles) if r["SubjectEntity"] in subjects};target_paths=source_paths(a.target_reasoning_dir,a.target_self_choice,a.target_prior_dir,a.target_split);target_paths["extra"]=a.target_extra_source;ss={n:load(target_paths[n],subjects) for n in SOURCE_NAMES};ranked_by_subject={};margin_switches=[]
 for row in target_rows:
  s=row["SubjectEntity"];cand=set(bb.get(s,set()))
  for src in ss.values():cand|=set(src.get(s,()))
  ranked=[]
  for v in cand:
   vec,support=features(s,v,bb,ss,pp,cats);ranked.append((float(sigmoid(np.asarray(vec)@w)),support,-num(v),v))
  ranked.sort(reverse=True);ranked_by_subject[s]=ranked
  if ranked and ranked[0][3] not in bb.get(s,[]):
   base_score=max((p for p,_,_,v in ranked if v in bb.get(s,[])),default=-1.0)
   margin_switches.append((ranked[0][0]-base_score,s))
 eligible_margin=margin_switches
 if a.mode == "margin_down":
  eligible_margin=[item for item in margin_switches if bb.get(item[1]) and ranked_by_subject[item[1]][0][3] not in bb[item[1]] and num(ranked_by_subject[item[1]][0][3]) < min(num(v) for v in bb[item[1]])]
 selected_margin={s for _,s in sorted(eligible_margin,reverse=True)[:a.switch_budget]}
 pred=[];audit=[]
 for row in target_rows:
  s=row["SubjectEntity"];ranked=ranked_by_subject[s]
  if ranked and (a.mode == "top1" or (a.mode == "top1_or_base" and ranked[0][0] >= a.threshold) or (a.mode in ("margin_top","margin_down") and s in selected_margin)):
   vals=[ranked[0][3]]
  else: vals=list(bb.get(s,[]))
  pred.append({"SubjectEntity":s,"Relation":"hasCapacity","ObjectEntities":vals});audit.append({"SubjectEntity":s,"chosen":vals,"margin_selected":s in selected_margin,"ranked":[{"value":v,"probability":p,"support":sup} for p,sup,_,v in ranked[:10]]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,pred);write_jsonl(a.output.with_suffix(".audit.jsonl"),audit);manifest={"policy":{"l2":a.l2,"positive_weight":1.0,"mode":a.mode,"threshold":a.threshold,"switch_budget":a.switch_budget,"steps":2500},"training_subjects":len(train_subjects),"training_candidates":len(y),"training_positive_candidates":int(sum(y)),"feature_count":len(w),"target_split":a.target_split,"target_rows":len(pred),"sources":{n:{"train":str(train_paths[n]),"target":str(target_paths[n])} for n in SOURCE_NAMES},"output":str(a.output)};a.output.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2)+"\n");print(json.dumps(manifest,indent=2))
if __name__=="__main__":main()
