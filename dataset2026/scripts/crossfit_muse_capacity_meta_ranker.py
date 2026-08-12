#!/usr/bin/env python3
"""Cross-fit a deterministic logistic ranker over deployable Muse capacity candidates."""
from __future__ import annotations
import argparse,hashlib,json,math,re
from collections import defaultdict
from pathlib import Path
import numpy as np
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,read_jsonl,write_jsonl

def fold(s,n=5):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],"big")%n
def load(path,keys):return {r["SubjectEntity"]:canonical_objects(r) for r in read_jsonl(path) if r.get("Relation")=="hasCapacity" and r.get("SubjectEntity") in keys}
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
 return {k:str(d.get(k) or "unknown").strip().casefold() for k in ("sport","level","form","setting","country","era")}

def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-30,30)))
def fit_logistic(X,y,l2,pos_weight,steps=2500):
 w=np.zeros(X.shape[1]);weights=np.where(y>0,pos_weight,1.0)
 for t in range(steps):
  p=sigmoid(X@w);g=X.T@((p-y)*weights)/weights.sum()+l2*np.r_[0,w[1:]]
  lr=.4/math.sqrt(1+t/100);w-=lr*g
 return w
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--gold",type=Path,required=True);ap.add_argument("--base",type=Path,required=True);ap.add_argument("--profiles",type=Path,required=True);ap.add_argument("--reasoning-dir",type=Path,required=True);ap.add_argument("--self-choice",type=Path,required=True);ap.add_argument("--prior-dir",type=Path,required=True);ap.add_argument("--extra-source",type=Path,action="append",default=[]);ap.add_argument("--max-reasoning-alternatives",type=int,default=5);ap.add_argument("--profile-interactions",action="store_true");ap.add_argument("--output-dir",type=Path,required=True);a=ap.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 base_rows=[r for r in read_jsonl(a.base) if r["Relation"]=="hasCapacity"];subjects=[r["SubjectEntity"] for r in base_rows];keys=set(subjects);gold={r["SubjectEntity"]:{norm(v) for v in canonical_objects(r)} for r in read_jsonl(a.gold) if r["Relation"]=="hasCapacity" and r["SubjectEntity"] in keys};base={s:[norm(v) for v in vals] for s,vals in load(a.base,keys).items()}
 source_paths={
  "final":a.reasoning_dir/"final_only.predictions.jsonl","alt1":a.reasoning_dir/"alternative_1_only.predictions.jsonl","largest":a.reasoning_dir/"largest_mentioned_only.predictions.jsonl","plus1":a.reasoning_dir/"final_plus_alternative_1.predictions.jsonl","plus2":a.reasoning_dir/"final_plus_alternative_2.predictions.jsonl","plus3":a.reasoning_dir/"final_plus_alternative_3.predictions.jsonl","plus5":a.reasoning_dir/"final_plus_alternative_5.predictions.jsonl","pluslargest":a.reasoning_dir/"final_plus_largest_alternative.predictions.jsonl","self":a.self_choice,
 "prior0":a.prior_dir/"type_min_0.oof.predictions.jsonl","prior8":a.prior_dir/"type_min_8.oof.predictions.jsonl","prior12":a.prior_dir/"type_min_12.oof.predictions.jsonl","prior20":a.prior_dir/"type_min_20.oof.predictions.jsonl"}
 for i,path in enumerate(a.extra_source):source_paths[f"extra{i}"]=path
 if a.max_reasoning_alternatives < 5:source_paths.pop("plus5",None)
 if a.max_reasoning_alternatives < 3:source_paths.pop("plus3",None)
 sources={name:{s:{norm(v) for v in vals} for s,vals in load(path,keys).items()} for name,path in source_paths.items() if path.exists()};profiles={r["SubjectEntity"]:profile(raw_content(r)) for r in read_jsonl(a.profiles) if r["SubjectEntity"] in keys}
 cats=sorted({f"{k}={v}" for p in profiles.values() for k,v in p.items()});cat_index={v:i for i,v in enumerate(cats)};snames=sorted(sources)
 rows=[];by_subject=defaultdict(list)
 for s in subjects:
  candidates=set(base.get(s,()))
  for src in sources.values():candidates|=src.get(s,set())
  for v in candidates:
   x=num(v);flags=[float(v in sources[n].get(s,set())) for n in snames];support=sum(flags);digits=len(str(int(x))) if x else 0
   continuous=[1.0,math.log10(max(x,1)),digits,float(x%1000==0),float(x%500==0),float(x%100==0),float(v in base.get(s,())),support/len(snames),float(v in sources.get("final",{}).get(s,set())),float(v in sources.get("alt1",{}).get(s,set())),float(v in sources.get("largest",{}).get(s,set())),float(v in sources.get("self",{}).get(s,set()))]
   vec=continuous+flags+[0.0]*len(cats)
   active=[]
   for k,val in profiles.get(s,{}).items():
    ci=cat_index[f"{k}={val}"];vec[len(continuous)+len(flags)+ci]=1.0;active.append(ci)
   if a.profile_interactions:
    interaction=(continuous[1]/6.0,continuous[3],continuous[4],continuous[6],continuous[7],continuous[8],continuous[11])
    block=[0.0]*(len(cats)*len(interaction))
    for ci in active:
     start=ci*len(interaction);block[start:start+len(interaction)]=interaction
    vec+=block
   rec={"subject":s,"value":v,"x":vec,"y":float(v in gold[s]),"support":support};by_subject[s].append(len(rows));rows.append(rec)
 X=np.asarray([r["x"] for r in rows],float);y=np.asarray([r["y"] for r in rows],float);subj=np.asarray([r["subject"] for r in rows]);results=[]
 for l2 in (.0001,.001,.01,.1,1.0):
  for pw in (1.0,2.0,4.0,8.0):
   scores=np.zeros(len(rows))
   for f in range(5):
    tr=np.asarray([fold(s)!=f for s in subj]);te=~tr;w=fit_logistic(X[tr],y[tr],l2,pw);scores[te]=sigmoid(X[te]@w)
   modes=[("top1",0.0),("top1_if_p25",.25),("top1_if_p40",.40)]
   modes += [(f"top1_or_base_p{int(threshold*100):02d}",threshold) for threshold in (.02,.05,.08,.10,.12,.15,.18,.20,.22,.25,.30,.35,.40)]
   for mode,threshold in modes:
    preds=[]
    for s in subjects:
     ids=by_subject[s];best=max(ids,key=lambda i:(scores[i],rows[i]["support"],-num(rows[i]["value"])));value=rows[best]["value"]
     if mode=="top1_if_p25" and scores[best]<.25:vals=[]
     elif mode=="top1_if_p40" and scores[best]<.40:vals=[]
     elif mode.startswith("top1_or_base") and scores[best]<threshold:vals=base.get(s,[])
     else:vals=[value]
     preds.append({"SubjectEntity":s,"Relation":"hasCapacity","ObjectEntities":vals})
    metric=evaluate_matching_predictions(preds,list(read_jsonl(a.gold)))["hasCapacity"];results.append({"l2":l2,"positive_weight":pw,"mode":mode,"threshold":threshold,"f1":metric["macro-f1"],"precision":metric["macro-p"],"recall":metric["macro-r"],"avg_predictions":metric["avg. #preds"],"predictions":preds})
   # Calibration-invariant switch budget: rank only rows where top choice differs
   # from the active base, using within-subject top-vs-base probability margin.
   switches=[];switches_nonempty=[];switches_down=[]
   for s in subjects:
    ids=by_subject[s];best=max(ids,key=lambda i:(scores[i],rows[i]["support"],-num(rows[i]["value"])))
    base_ids=[i for i in ids if rows[i]["value"] in base.get(s,[])]
    base_score=max((scores[i] for i in base_ids),default=-1.0)
    if rows[best]["value"] not in base.get(s,[]):
     item=(scores[best]-base_score,s,best);switches.append(item)
     if base.get(s,[]):
      switches_nonempty.append(item)
      if num(rows[best]["value"]) < min(num(v) for v in base[s]):switches_down.append(item)
   switches.sort(reverse=True)
   for budget in (1,2,3,4,5,6,8,10,12,15,20,25):
    selected={s:i for _,s,i in switches[:budget]};preds=[]
    for s in subjects:
     vals=[rows[selected[s]]["value"]] if s in selected else base.get(s,[])
     preds.append({"SubjectEntity":s,"Relation":"hasCapacity","ObjectEntities":vals})
    metric=evaluate_matching_predictions(preds,list(read_jsonl(a.gold)))["hasCapacity"]
    results.append({"l2":l2,"positive_weight":pw,"mode":f"margin_top_{budget}","threshold":None,"switch_budget":budget,"f1":metric["macro-f1"],"precision":metric["macro-p"],"recall":metric["macro-r"],"avg_predictions":metric["avg. #preds"],"predictions":preds})
   for label,pool in (("margin_nonempty",switches_nonempty),("margin_down",switches_down)):
    pool.sort(reverse=True)
    for budget in (1,2,3,4,5,6,8,10):
     selected={s:i for _,s,i in pool[:budget]};preds=[]
     for s in subjects:
      vals=[rows[selected[s]]["value"]] if s in selected else base.get(s,[])
      preds.append({"SubjectEntity":s,"Relation":"hasCapacity","ObjectEntities":vals})
     metric=evaluate_matching_predictions(preds,list(read_jsonl(a.gold)))["hasCapacity"]
     results.append({"l2":l2,"positive_weight":pw,"mode":f"{label}_top_{budget}","threshold":None,"switch_budget":budget,"f1":metric["macro-f1"],"precision":metric["macro-p"],"recall":metric["macro-r"],"avg_predictions":metric["avg. #preds"],"predictions":preds})
 results.sort(key=lambda r:(-r["f1"],-r["precision"],r["l2"],r["positive_weight"],r["mode"]));best=results[0];out=a.output_dir/"best.crossfit.predictions.jsonl";write_jsonl(out,best.pop("predictions"));summary=[]
 for r in results:
  r.pop("predictions",None);summary.append(r)
 report={"rows":len(rows),"subjects":len(subjects),"positive_candidates":int(y.sum()),"profile_interactions":a.profile_interactions,"sources":{k:str(v) for k,v in source_paths.items() if k in sources},"feature_count":X.shape[1],"best":{**best,"predictions":str(out)},"results":summary};(a.output_dir/"report.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps({"best":report["best"],"top10":summary[:10],"feature_count":X.shape[1],"positive_candidates":int(y.sum())},indent=2))
if __name__=="__main__":main()
