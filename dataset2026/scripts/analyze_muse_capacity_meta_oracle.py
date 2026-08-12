#!/usr/bin/env python3
"""Measure exact-gold coverage of saved same-Muse capacity candidate sources."""
from __future__ import annotations
import argparse,glob,json
from collections import Counter,defaultdict
from pathlib import Path
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,read_jsonl,write_jsonl
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--gold",type=Path,required=True);ap.add_argument("--base",type=Path,required=True);ap.add_argument("--source",action="append",default=[]);ap.add_argument("--output-dir",type=Path,required=True);a=ap.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 base_rows=[r for r in read_jsonl(a.base) if r["Relation"]=="hasCapacity"];keys=[r["SubjectEntity"] for r in base_rows];keyset=set(keys);gold={r["SubjectEntity"]:canonical_objects(r) for r in read_jsonl(a.gold) if r["Relation"]=="hasCapacity" and r["SubjectEntity"] in keyset};base={r["SubjectEntity"]:canonical_objects(r) for r in base_rows}
 files=[]
 for pattern in a.source:files.extend(sorted(glob.glob(pattern)))
 files=list(dict.fromkeys(files));sources={};pool=defaultdict(dict);support=defaultdict(Counter)
 for f in files:
  rows={r["SubjectEntity"]:canonical_objects(r) for r in read_jsonl(Path(f)) if r.get("Relation")=="hasCapacity" and r.get("SubjectEntity") in keyset}
  if not rows:continue
  sources[f]=rows
  for s,vals in rows.items():
   for v in vals:pool[s].setdefault(v,[]).append(f);support[s][v]+=1
 oracle=[];top_support=[];source_stats=[]
 for f,rows in sources.items():
  hit=sum(bool(set(rows.get(s,()))&set(gold[s])) for s in keys);source_stats.append({"path":f,"covered_keys":len(rows),"oracle_hit_rows":hit})
 for s in keys:
  hits=[v for v in pool[s] if v in set(gold[s])];oracle.append({"SubjectEntity":s,"Relation":"hasCapacity","ObjectEntities":hits[:1]})
  ranked=sorted(support[s],key=lambda v:(-support[s][v],v));top_support.append({"SubjectEntity":s,"Relation":"hasCapacity","ObjectEntities":ranked[:1]})
 oracle_path=a.output_dir/"oracle.predictions.jsonl";top_path=a.output_dir/"top_support.predictions.jsonl";write_jsonl(oracle_path,oracle);write_jsonl(top_path,top_support)
 report={"keys":len(keys),"source_files":len(sources),"candidate_values":sum(len(v) for v in pool.values()),"rows_with_any_candidate":sum(bool(pool[s]) for s in keys),"rows_with_gold_in_pool":sum(bool(set(pool[s])&set(gold[s])) for s in keys),"base":evaluate_matching_predictions(base_rows,list(read_jsonl(a.gold)))["hasCapacity"],"oracle":evaluate_matching_predictions(oracle,list(read_jsonl(a.gold)))["hasCapacity"],"top_support":evaluate_matching_predictions(top_support,list(read_jsonl(a.gold)))["hasCapacity"],"source_stats":sorted(source_stats,key=lambda x:-x["oracle_hit_rows"]),"oracle_predictions":str(oracle_path),"top_support_predictions":str(top_path)}
 (a.output_dir/"report.json").write_text(json.dumps(report,indent=2)+"\n");print(json.dumps({k:report[k] for k in ("keys","source_files","candidate_values","rows_with_gold_in_pool","base","oracle","top_support")},indent=2))
if __name__=="__main__":main()
