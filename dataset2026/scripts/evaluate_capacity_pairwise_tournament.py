#!/usr/bin/env python3
"""Evaluate fixed Copeland variants over order-balanced capacity duels."""
from __future__ import annotations
import argparse, hashlib, json, re
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions, read_jsonl, write_jsonl
def choice(r):
 t=raw_content(r)
 try:d=json.loads(t);v=str(d.get('choice','')).replace(',','').strip()
 except Exception:
  m=re.search(r'(?<!\d)\d{3,6}(?!\d)',t);v=m.group() if m else ''
 return v if v in {r['candidate_left'],r['candidate_right']} else ''
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);g=defaultdict(list)
 for r in read_jsonl(a.responses):g[r['SubjectEntity']].append(r)
 policies={k:[] for k in ('unanimous','halfpoint','borda')};audit=[]
 for s,rows in g.items():
  pool=[];pairs=defaultdict(list)
  for r in rows:
   for v in r['pair_values']:
    if v not in pool:pool.append(v)
   pairs[tuple(r['pair_values'])].append(choice(r))
  scores={name:{v:0.0 for v in pool} for name in policies}
  for pair,cs in pairs.items():
   a0,b0=pair;valid=[c for c in cs if c in pair]
   if len(valid)==2 and valid[0]==valid[1]:scores['unanimous'][valid[0]]+=1
   if len(valid)==2:
    for c in valid:scores['halfpoint'][c]+=.5
   elif len(valid)==1:scores['halfpoint'][valid[0]]+=1
   for c in valid:scores['borda'][c]+=1
  winners={}
  for name in policies:
   winner=max(pool,key=lambda v:(scores[name][v],-pool.index(v))) if pool else '';winners[name]=winner;policies[name].append({'SubjectEntity':s,'Relation':'hasCapacity','ObjectEntities':[winner] if winner else []})
  audit.append({'SubjectEntity':s,'pool':pool,'pair_choices':{f'{x}|{y}':cs for (x,y),cs in pairs.items()},'scores':scores,'winners':winners})
 report={}
 gold=read_jsonl(a.gold)
 for name,preds in policies.items():
  path=a.output_dir/f'{name}.predictions.jsonl';write_jsonl(path,preds);report[name]={'score':evaluate_matching_predictions(preds,gold)['hasCapacity'],'predictions':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 write_jsonl(a.output_dir/'audit.jsonl',audit);report['responses_sha256']=hashlib.sha256(a.responses.read_bytes()).hexdigest();(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
