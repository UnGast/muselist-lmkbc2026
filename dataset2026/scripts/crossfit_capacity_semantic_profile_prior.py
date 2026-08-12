#!/usr/bin/env python3
"""Cross-fit exact capacity priors over capacity-blind semantic profiles."""
from __future__ import annotations
import argparse,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,read_jsonl,write_jsonl
FIELDS=("sport","level","form","setting","country","era")
def fold(s,n=5):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],"big")%n
def parse(raw):
 try:d=json.loads(raw)
 except Exception:
  m=re.search(r"\{.*\}",raw,re.S)
  try:d=json.loads(m.group(0)) if m else {}
  except Exception:d={}
 return {k:str(d.get(k) or "unknown").strip().casefold() for k in FIELDS}
def sig(p,fields):return tuple(p[f] for f in fields)
def top_values(rows,n):
 c=Counter(v for r in rows for v in canonical_objects(r));return tuple(v for v,_ in c.most_common(n))
def f1(pred,gold):return evaluate_matching_predictions(pred,gold)["hasCapacity"]["macro-f1"]
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--profiles",type=Path,required=True);ap.add_argument("--train",type=Path,required=True);ap.add_argument("--base",type=Path,required=True);ap.add_argument("--output-dir",type=Path,required=True);a=ap.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 profiles={r["SubjectEntity"]:parse(raw_content(r)) for r in read_jsonl(a.profiles)};base_map={(r["SubjectEntity"],r["Relation"]):r for r in read_jsonl(a.base)}
 # Score only the exact current-component key universe. The current train component
 # intentionally omits demonstration rows; treating those absent keys as empty would
 # create an artificial fallback gain that cannot correspond to deployment behavior.
 train=[r for r in read_jsonl(a.train) if r["Relation"]=="hasCapacity" and r["SubjectEntity"] in profiles and (r["SubjectEntity"],"hasCapacity") in base_map]
 schemes=[("sport_form_country",("sport","form","country")),("sport_level_form",("sport","level","form")),("sport_form_setting",("sport","form","setting")),("sport_country",("sport","country")),("sport_form",("sport","form")),("form_country",("form","country"))]
 results=[]
 for name,fields in schemes:
  for topn in (1,2,3):
   alt=[]
   for held in train:
    fit=[r for r in train if fold(r["SubjectEntity"])!=fold(held["SubjectEntity"])]
    groups=defaultdict(list)
    for r in fit:groups[sig(profiles[r["SubjectEntity"]],fields)].append(r)
    exact=groups.get(sig(profiles[held["SubjectEntity"]],fields),[])
    # Back off by removing the final field, then to global modes.
    if not exact and len(fields)>1:
     back=fields[:-1];exact=[r for r in fit if sig(profiles[r["SubjectEntity"]],back)==sig(profiles[held["SubjectEntity"]],back)]
    vals=top_values(exact,topn) if exact else ()
    alt.append({"SubjectEntity":held["SubjectEntity"],"Relation":"hasCapacity","ObjectEntities":list(vals)})
   base=[base_map.get((r["SubjectEntity"],"hasCapacity"),{"SubjectEntity":r["SubjectEntity"],"Relation":"hasCapacity","ObjectEntities":[]}) for r in train]
   amap={r["SubjectEntity"]:r for r in alt}
   policies={"alternate":alt,"base":base,"fallback_empty":[],"union":[],"intersection":[]}
   for b in base:
    av=amap[b["SubjectEntity"]]["ObjectEntities"];bv=canonical_objects(b);common=set(av)
    policies["fallback_empty"].append({"SubjectEntity":b["SubjectEntity"],"Relation":"hasCapacity","ObjectEntities":bv or av})
    policies["union"].append({"SubjectEntity":b["SubjectEntity"],"Relation":"hasCapacity","ObjectEntities":list(dict.fromkeys(bv+av))})
    policies["intersection"].append({"SubjectEntity":b["SubjectEntity"],"Relation":"hasCapacity","ObjectEntities":[v for v in bv if v in common]})
   scores={k:f1(v,train) for k,v in policies.items()};tag=f"{name}_top{topn}";path=a.output_dir/f"{tag}.alternate.predictions.jsonl";write_jsonl(path,alt);results.append({"scheme":name,"fields":fields,"topn":topn,"scores":scores,"alternate":str(path)})
 results.sort(key=lambda x:(-max(x["scores"].values()),x["scheme"],x["topn"]));report={"profiles":str(a.profiles),"rows":len(train),"results":results};(a.output_dir/"report.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps({"best":results[:8],"report":str(a.output_dir/"report.json")},indent=2))
if __name__=="__main__":main()
