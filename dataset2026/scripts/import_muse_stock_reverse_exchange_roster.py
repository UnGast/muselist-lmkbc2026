#!/usr/bin/env python3
"""Transpose exchange-first roster responses into company predictions."""
from __future__ import annotations
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import dedupe_preserve_order,evaluate_matching_predictions,normalize_string,read_jsonl,write_jsonl
def parse(t):
 try:o=json.loads(t)
 except Exception:
  try:o=json.loads(t[t.find('{'):t.rfind('}')+1])
  except Exception:o={}
 return o.get('companies',[]) if isinstance(o,dict) and isinstance(o.get('companies'),list) else []
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);by=defaultdict(list);display={}
 all_companies=[]
 for r in read_jsonl(a.responses):
  for c in r['candidate_companies']:display[normalize_string(c)]=c
  for c in r['candidate_companies']:
   if c not in all_companies:all_companies.append(c)
  for c in parse(raw_content(r)):
   n=normalize_string(str(c))
   if n in display:by[display[n]].append(r['exchange'])
 rows=[{'SubjectEntity':c,'Relation':'companyTradesAtStockExchange','ObjectEntities':dedupe_preserve_order(by[c])} for c in all_companies];path=a.output_dir/'reverse_roster.predictions.jsonl';write_jsonl(path,rows);s=evaluate_matching_predictions(rows,list(read_jsonl(a.gold)))['companyTradesAtStockExchange'];report={'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'f1':s['macro-f1'],'precision':s['macro-p'],'recall':s['macro-r'],'predictions':str(path),'predictions_sha256':hashlib.sha256(path.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
