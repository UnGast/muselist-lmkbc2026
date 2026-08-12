#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions,read_jsonl,write_jsonl
def yes(t):
 try:return json.loads(t).get('belongs_to_target') is True
 except Exception:return bool(re.search(r'"belongs_to_target"\s*:\s*true',t,re.I))
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--responses',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);v=defaultdict(Counter);vals={}
 for r in read_jsonl(a.responses):v[r['SubjectEntity']][int(r['candidate_index'])]+=yes(raw_content(r));vals[(r['SubjectEntity'],int(r['candidate_index']))]=r['candidate']
 base=[r for r in read_jsonl(a.base) if r.get('Relation')=='hasArea'];out=[];changes=[]
 for r in base:
  s=r['SubjectEntity'];switch=s in v and v[s][1]>=2 and v[s][1]>v[s][0];obj=[vals[(s,1)]] if switch else r['ObjectEntities'];out.append({'SubjectEntity':s,'Relation':'hasArea','ObjectEntities':obj})
  if switch:changes.append({'SubjectEntity':s,'votes':dict(v[s]),'selected':obj})
 pred=a.output_dir/'predictions.jsonl';write_jsonl(pred,out);write_jsonl(a.output_dir/'changes.jsonl',changes);rep={'base':evaluate_matching_predictions(base,read_jsonl(a.gold))['hasArea'],'selected':evaluate_matching_predictions(out,read_jsonl(a.gold))['hasArea'],'changes':len(changes),'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'predictions_sha256':hashlib.sha256(pred.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
