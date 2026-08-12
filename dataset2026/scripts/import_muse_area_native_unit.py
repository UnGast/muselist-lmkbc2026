#!/usr/bin/env python3
"""Convert native-unit area responses to deterministic square-kilometre candidates."""
from __future__ import annotations
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions,read_jsonl,write_jsonl
F={'sqmi':2.5899881103,'hectare':0.01,'acre':0.0040468564}
def val(r):
 try:o=json.loads(raw_content(r));x=float(str(o.get('value')).replace(',',''))
 except Exception:return None
 return x*F[r['unit']] if x>0 else None
def fmt(x):
 # Generate fixed deterministic precision surfaces; official numeric matching tolerates close values.
 return str(int(round(x))) if x>=100 else (f'{x:.6f}'.rstrip('0').rstrip('.'))
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);by=defaultdict(dict)
 for r in read_jsonl(a.responses):
  x=val(r)
  if x is not None:by[r['SubjectEntity']][r['unit']]=fmt(x)
 subjects=[]
 for r in read_jsonl(a.gold):
  if r.get('Relation')=='hasArea' and r['SubjectEntity'] in {x['SubjectEntity'] for x in read_jsonl(a.responses)}:subjects.append(r['SubjectEntity'])
 policies={}
 for unit in F:
  rows=[{'SubjectEntity':s,'Relation':'hasArea','ObjectEntities':[by[s][unit]] if unit in by[s] else []} for s in subjects];path=a.output_dir/f'{unit}.predictions.jsonl';write_jsonl(path,rows);sc=evaluate_matching_predictions(rows,list(read_jsonl(a.gold)))['hasArea'];policies[unit]={'f1':sc['macro-f1'],'precision':sc['macro-p'],'recall':sc['macro-r'],'nonempty':sum(bool(r['ObjectEntities']) for r in rows),'predictions':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 report={'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'policies':policies};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
