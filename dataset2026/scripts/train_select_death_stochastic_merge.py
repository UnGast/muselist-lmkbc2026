#!/usr/bin/env python3
"""Select a stochastic death-city merge on train and transfer it unchanged."""
from __future__ import annotations
import argparse, json
from copy import deepcopy
from pathlib import Path
from lmkbc_utils import canonical_objects, evaluate_predictions, normalize_string, read_jsonl, write_jsonl

REL="personHasCityOfDeath"
def key(r): return (r["SubjectEntity"],r["Relation"])
def dedupe(xs):
 out=[];seen=set()
 for x in xs:
  n=normalize_string(x)
  if n and n not in seen:seen.add(n);out.append(x)
 return out
def merge(base,alt,mode):
 if mode=="replace":return alt
 if mode=="union":return dedupe(base+alt)
 if mode=="fallback_empty":return alt if not base and alt else base
 if mode=="fallback_nonempty":return alt if alt else base
 if mode=="intersection":
  aset={normalize_string(x) for x in alt};return [x for x in base if normalize_string(x) in aset]
 raise ValueError(mode)
def apply(base_path,alt_path,mode):
 rows=deepcopy(read_jsonl(base_path)); amap={key(r):canonical_objects(r) for r in read_jsonl(alt_path) if r["Relation"]==REL}
 for r in rows:
  if r["Relation"]==REL and key(r) in amap:r["ObjectEntities"]=merge(canonical_objects(r),amap[key(r)],mode)
 return rows
def main():
 p=argparse.ArgumentParser();p.add_argument('--train-base',type=Path,required=True);p.add_argument('--train-dir',type=Path,required=True);p.add_argument('--train-gold',type=Path,required=True);p.add_argument('--target-base',type=Path,required=True);p.add_argument('--target-dir',type=Path,required=True);p.add_argument('--target-gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 modes=['replace','union','fallback_empty','fallback_nonempty','intersection']; runs=[]
 for tp in sorted(a.train_dir.glob('support_*_top_*.predictions.jsonl')):
  for mode in modes:
   rows=apply(a.train_base,tp,mode);s=evaluate_predictions(rows,read_jsonl(a.train_gold))[REL]
   runs.append({'source':tp.name,'mode':mode,'f1':s['macro-f1'],'precision':s['macro-p'],'recall':s['macro-r']})
 runs.sort(key=lambda x:(-x['f1'],-x['precision'],-x['recall'],x['source'],x['mode']));win=runs[0]
 target_source=a.target_dir/win['source'];out=apply(a.target_base,target_source,win['mode']);op=a.output_dir/'predictions.jsonl';write_jsonl(op,out);ts=evaluate_predictions(out,read_jsonl(a.target_gold));bs=evaluate_predictions(read_jsonl(a.target_base),read_jsonl(a.target_gold));report={'selection_rule':'maximum released-train relation macro-F1, then precision, recall, source, mode','winner':win,'train_runs':runs,'target_source':str(target_source),'target_baseline_macro_f1':bs['*** All Relations ***']['macro-f1'],'target_baseline_relation_f1':bs[REL]['macro-f1'],'target_macro_f1':ts['*** All Relations ***']['macro-f1'],'target_relation_f1':ts[REL]['macro-f1'],'output':str(op)};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ('winner','target_baseline_macro_f1','target_baseline_relation_f1','target_macro_f1','target_relation_f1','output')},indent=2))
if __name__=='__main__':main()
