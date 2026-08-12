#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,normalize_string,parse_object_list,read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--minimums',default='1,2,3',help='Comma-separated support thresholds to evaluate; use 2 for a frozen validation transfer.');a=p.parse_args();minimums=tuple(int(value) for value in a.minimums.split(',') if value.strip());
 if not minimums or any(value not in (1,2,3) for value in minimums):raise SystemExit('--minimums must be a non-empty subset of 1,2,3')
 a.output_dir.mkdir(parents=True,exist_ok=True);base_rows=[r for r in read_jsonl(a.base) if r.get('Relation')=='companyTradesAtStockExchange'];base={r['SubjectEntity']:canonical_objects(r) for r in base_rows};votes=defaultdict(Counter);views=defaultdict(dict)
 for r in read_jsonl(a.responses):
  vals=parse_object_list(raw_content(r));excluded=normalize_string(r.get('excluded_exchange',''))
  vals=[v for v in vals if normalize_string(v)!=excluded][:1];views[r['SubjectEntity']][r['variant']]=vals
  for v in vals:votes[r['SubjectEntity']][v]+=1
 gold_rows=list(read_jsonl(a.gold));report={'base':evaluate_matching_predictions(base_rows,gold_rows)['companyTradesAtStockExchange'],'policies':{}}
 for minimum in minimums:
  rows=[]
  for r in base_rows:
   s=r['SubjectEntity'];add=[v for v,n in votes[s].most_common() if n>=minimum];vals=base[s]+[v for v in add if normalize_string(v) not in {normalize_string(x) for x in base[s]}];rows.append({'SubjectEntity':s,'Relation':'companyTradesAtStockExchange','ObjectEntities':vals})
  path=a.output_dir/f'union_min{minimum}.predictions.jsonl';write_jsonl(path,rows);report['policies'][str(minimum)]={'score':evaluate_matching_predictions(rows,gold_rows)['companyTradesAtStockExchange'],'changes':sum(set(canonical_objects(r))!=set(base[r['SubjectEntity']]) for r in rows),'predictions':str(path)}
 write_jsonl(a.output_dir/'audit.jsonl',[{'SubjectEntity':s,'base':base[s],'views':views[s],'votes':dict(votes[s])} for s in base]);(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
