#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def parse(t):
 try:d=json.loads(t)
 except Exception:
  m=re.search(r'\{.*\}',t,re.S)
  try:d=json.loads(m.group()) if m else {}
  except:d={}
 def y(k):
  v=d.get(k);return int(v) if isinstance(v,(int,float)) and 500<=int(v)<=2100 else None
 return {k:y(k) for k in ('candidate_birth_year','candidate_death_year','award_start_year','award_end_year')}
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);audit=[];tp=fp=tn=fn=0
 for r in read_jsonl(a.responses):
  d=parse(raw_content(r));impossible=bool((d['candidate_death_year'] and d['award_start_year'] and d['candidate_death_year']<d['award_start_year']) or (d['candidate_birth_year'] and d['award_end_year'] and d['candidate_birth_year']>d['award_end_year']));truth=bool(r['gate_label']);pred=not impossible;bucket='tp' if pred and truth else 'fp' if pred else 'fn' if truth else 'tn';tp+=bucket=='tp';fp+=bucket=='fp';tn+=bucket=='tn';fn+=bucket=='fn';audit.append({'SubjectEntity':r['SubjectEntity'],'candidate':r['candidate'],'truth':truth,**d,'eligible':pred,'bucket':bucket})
 prec=tp/(tp+fp) if tp+fp else 0;rec=tp/(tp+fn) if tp+fn else 0;f1=2*prec*rec/(prec+rec) if prec+rec else 0;rep={'pairs':len(audit),'tp':tp,'fp':fp,'tn':tn,'fn':fn,'precision':prec,'recall':rec,'f1':f1,'rejected':tn+fn,'false_rejections':fn,'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest()};write_jsonl(a.output_dir/'audit.jsonl',audit);(a.output_dir/'report.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
