#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions,read_jsonl,write_jsonl
def choice(text):
 try:v=json.loads(text);return int(v['choice']) if int(v['choice']) in (0,1) else None
 except Exception:
  m=re.search(r'"choice"\s*:\s*([01])',text);return int(m.group(1)) if m else None
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--responses',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--minimum',type=int,default=2);p.add_argument('--variant',default='');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);votes=defaultdict(Counter);choices={}
 for r in read_jsonl(a.responses):
  if a.variant and r.get('variant')!=a.variant:continue
  c=choice(raw_content(r));votes[r['SubjectEntity']][c]+=1;choices[r['SubjectEntity']]=r['choices']
 base=[r for r in read_jsonl(a.base) if r.get('Relation')=='hasArea'];out=[];changes=[]
 for r in base:
  subject=r['SubjectEntity'];use= votes[subject][1]>=a.minimum if subject in votes else False;vals=[choices[subject][1]] if use else r['ObjectEntities'];out.append({'SubjectEntity':subject,'Relation':'hasArea','ObjectEntities':vals})
  if use:changes.append({'SubjectEntity':subject,'votes':dict(votes[subject]),'selected':vals})
 pred=a.output_dir/'predictions.jsonl';write_jsonl(pred,out);write_jsonl(a.output_dir/'changes.jsonl',changes);report={'base':evaluate_matching_predictions(base,read_jsonl(a.gold))['hasArea'],'selected':evaluate_matching_predictions(out,read_jsonl(a.gold))['hasArea'],'changes':len(changes),'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'predictions_sha256':hashlib.sha256(pred.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
