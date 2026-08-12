#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,re,hashlib
from collections import Counter,defaultdict
from pathlib import Path
from lmkbc_utils import evaluate_matching_predictions,read_jsonl,write_jsonl
def parse(raw):
 try:v=json.loads(raw)
 except json.JSONDecodeError:
  m=re.search(r'\{.*\}',raw,re.S)
  if not m:return None
  try:v=json.loads(m.group())
  except json.JSONDecodeError:return None
 if not isinstance(v,dict) or not isinstance(v.get('sections'),list) or not isinstance(v.get('sum'),int):return None
 seats=[x.get('seats') for x in v['sections'] if isinstance(x,dict)]
 if not seats or any(not isinstance(x,int) or x<=0 for x in seats) or sum(seats)!=v['sum']:return None
 return v['sum']
def main():
 p=argparse.ArgumentParser();p.add_argument('--responses',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);votes=defaultdict(Counter);audit=[]
 for r in read_jsonl(a.responses):
  value=parse(str(r.get('raw','')))
  if value is not None:votes[r['SubjectEntity']][value]+=1
 rows=[]
 subjects=[r for r in read_jsonl(a.gold) if r.get('Relation')=='hasCapacity'][:20]
 for g in subjects:
  winners=[str(v) for v,n in votes[g['SubjectEntity']].items() if n>=2];rows.append({'SubjectEntity':g['SubjectEntity'],'Relation':'hasCapacity','ObjectEntities':winners[:1]});audit.append({'SubjectEntity':g['SubjectEntity'],'votes':dict(votes[g['SubjectEntity']]),'selected':winners[:1]})
 out=a.output_dir/'predictions.jsonl';write_jsonl(out,rows);write_jsonl(a.output_dir/'audit.jsonl',audit);score=evaluate_matching_predictions(rows,subjects)['hasCapacity'];report={'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'score':score,'covered':sum(bool(r['ObjectEntities']) for r in rows),'passes':score['macro-f1']>=0.30,'predictions_sha256':hashlib.sha256(out.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
