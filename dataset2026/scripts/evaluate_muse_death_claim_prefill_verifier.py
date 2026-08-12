#!/usr/bin/env python3
"""Evaluate fixed keep rules for assistant-prefill death claim verdicts."""
from __future__ import annotations
import argparse,hashlib,json,re
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl,evaluate_matching_predictions

def verdict(text):
 m=re.search(r'\b(confirmed|contradicted|unknown)\b',text.lower());return m.group(1) if m else 'unknown'
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 by=defaultdict(dict);candidate={};audit=[]
 for r in read_jsonl(a.responses):
  key=(r['SubjectEntity'],r['Relation']);v=verdict(raw_content(r));by[key][r['variant']]=v;candidate[key]=r['candidate'];audit.append({'SubjectEntity':key[0],'candidate':r['candidate'],'variant':r['variant'],'verdict':v,'raw':raw_content(r)})
 base=read_jsonl(a.base); gold=read_jsonl(a.gold); policies={}
 rules={'keep_any_confirmed':lambda vs:'confirmed' in vs,'keep_majority_confirmed':lambda vs:vs.count('confirmed')>=2,'drop_any_contradicted':lambda vs:'contradicted' not in vs,'keep_unanimous_confirmed':lambda vs:vs.count('confirmed')==3}
 for name,fn in rules.items():
  rows=[]
  for r in base:
   copy=dict(r);key=(r['SubjectEntity'],r['Relation'])
   if key in by:
    vs=list(by[key].values());copy['ObjectEntities']=[candidate[key]] if fn(vs) else []
   rows.append(copy)
  path=a.output_dir/f'{name}.predictions.jsonl';write_jsonl(path,rows);score=evaluate_matching_predictions(rows,gold)['personHasCityOfDeath'];policies[name]={'macro_f1':score['macro-f1'],'macro_precision':score['macro-p'],'macro_recall':score['macro-r'],'empty':score['#empty preds'],'predictions':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 write_jsonl(a.output_dir/'audit.jsonl',audit);report={'responses':str(a.responses),'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'claims':len(by),'policies':policies};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
