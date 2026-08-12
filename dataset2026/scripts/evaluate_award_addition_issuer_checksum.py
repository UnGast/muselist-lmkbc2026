#!/usr/bin/env python3
"""Evaluate fixed checksum acceptance of geographic award additions."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,normalize_string,read_jsonl,write_jsonl
def accepted(r):
 try:v=json.loads(raw_content(r))
 except Exception:return False
 return v.get('association')=='recipient' and bool(str(v.get('issuer') or '').strip()) and bool(str(v.get('edition_or_category') or '').strip())
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--alternate',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);keep={(r['SubjectEntity'],normalize_string(r['candidate'])) for r in read_jsonl(a.responses) if accepted(r)};base=list(read_jsonl(a.base));alt={r['SubjectEntity']:r for r in read_jsonl(a.alternate) if r.get('Relation')=='awardWonBy'};out=[];adds=[]
 for r in base:
  c=dict(r)
  if r.get('Relation')=='awardWonBy':
   vals=canonical_objects(r);seen={normalize_string(v) for v in vals};new=[v for v in canonical_objects(alt.get(r['SubjectEntity'],{})) if normalize_string(v) not in seen and (r['SubjectEntity'],normalize_string(v)) in keep];c['ObjectEntities']=vals+new
   if new:adds.append({'SubjectEntity':r['SubjectEntity'],'additions':new})
  out.append(c)
 path=a.output_dir/'checksum_union.predictions.jsonl';write_jsonl(path,out);s=evaluate_matching_predictions(out,list(read_jsonl(a.gold)))['awardWonBy'];report={'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest(),'accepted_pairs':len(keep),'changed_awards':len(adds),'changes':adds,'f1':s['macro-f1'],'precision':s['macro-p'],'recall':s['macro-r'],'predictions':str(path),'predictions_sha256':hashlib.sha256(path.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
