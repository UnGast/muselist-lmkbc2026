#!/usr/bin/env python3
"""Import atomic historical exchange checks as empty-row fallbacks."""
from __future__ import annotations
import argparse,hashlib,json,re
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions,read_jsonl,write_jsonl
def listed(t):return bool(re.search(r'\blisted\b',t.lower())) and not bool(re.search(r'\bnot_listed\b',t.lower()))
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);by=defaultdict(list)
 for r in read_jsonl(a.responses):
  if listed(raw_content(r)):by[r['SubjectEntity']].append(r['exchange'])
 out=[]
 for r in read_jsonl(a.base):
  c=dict(r)
  if r.get('Relation')=='companyTradesAtStockExchange' and not r.get('ObjectEntities'):c['ObjectEntities']=by.get(r['SubjectEntity'],[])
  out.append(c)
 path=a.output_dir/'fallback.predictions.jsonl';write_jsonl(path,out);s=evaluate_matching_predictions(out,list(read_jsonl(a.gold)))['companyTradesAtStockExchange'];report={'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'filled_subjects':sum(bool(v) for v in by.values()),'f1':s['macro-f1'],'precision':s['macro-p'],'recall':s['macro-r'],'predictions':str(path),'predictions_sha256':hashlib.sha256(path.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
