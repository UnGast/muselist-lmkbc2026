#!/usr/bin/env python3
"""Extract canonical active/remembered exchanges from depositary records."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import dedupe_preserve_order,evaluate_matching_predictions,read_jsonl,write_jsonl
def obj(t):
 try:return json.loads(t)
 except Exception:
  try:return json.loads(t[t.find('{'):t.rfind('}')+1])
  except Exception:return {}
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);rows=[]
 for r in read_jsonl(a.responses):
  o=obj(raw_content(r));vals=[]
  home=o.get('home_security')
  if isinstance(home,dict) and home.get('status')=='active' and home.get('exchange'):vals.append(str(home['exchange']))
  for k in ('depositary_receipts','former_cross_listings'):
   for x in o.get(k,[]) if isinstance(o.get(k),list) else []:
    if isinstance(x,dict) and x.get('status')=='active' and x.get('exchange'):vals.append(str(x['exchange']))
  rows.append({'SubjectEntity':r['SubjectEntity'],'Relation':'companyTradesAtStockExchange','ObjectEntities':dedupe_preserve_order(vals)})
 path=a.output_dir/'active_exchanges.predictions.jsonl';write_jsonl(path,rows);s=evaluate_matching_predictions(rows,list(read_jsonl(a.gold)))['companyTradesAtStockExchange'];report={'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'f1':s['macro-f1'],'precision':s['macro-p'],'recall':s['macro-r'],'predictions':str(path),'predictions_sha256':hashlib.sha256(path.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
