#!/usr/bin/env python3
"""Evaluate fixed listing-status keep rules."""
from __future__ import annotations
import argparse,hashlib,json,re
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,normalize_string,read_jsonl,write_jsonl
def v(t):
 m=re.search(r'\b(active_exact|former_or_other_entity|unknown)\b',t.lower());return m.group(1) if m else 'unknown'
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);votes=defaultdict(list)
 for r in read_jsonl(a.responses):votes[(r['SubjectEntity'],normalize_string(r['exchange']))].append(v(raw_content(r)))
 policies={}
 rules={'drop_majority_former':lambda x:x.count('former_or_other_entity')<2,'keep_any_active':lambda x:'active_exact' in x,'keep_majority_active':lambda x:x.count('active_exact')>=2}
 for name,fn in rules.items():
  out=[]
  for r in read_jsonl(a.base):
   c=dict(r)
   if r.get('Relation')=='companyTradesAtStockExchange':c['ObjectEntities']=[x for x in canonical_objects(r) if fn(votes.get((r['SubjectEntity'],normalize_string(x)),[]))]
   out.append(c)
  path=a.output_dir/f'{name}.predictions.jsonl';write_jsonl(path,out);s=evaluate_matching_predictions(out,list(read_jsonl(a.gold)))['companyTradesAtStockExchange'];policies[name]={'f1':s['macro-f1'],'precision':s['macro-p'],'recall':s['macro-r'],'predictions':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 report={'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'pairs':len(votes),'policies':policies};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
