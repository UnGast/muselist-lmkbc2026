#!/usr/bin/env python3
"""Apply a frozen base-roster-size gate to geographic award additions."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import canonical_objects,read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--alternate',type=Path,required=True);p.add_argument('--max-base-roster',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 base=list(read_jsonl(a.base));alt={r['SubjectEntity']:r for r in read_jsonl(a.alternate) if r.get('Relation')=='awardWonBy'};out=[];changes=[]
 for r in base:
  c=dict(r)
  if r.get('Relation')=='awardWonBy' and len(canonical_objects(r))<=a.max_base_roster:
   vals=canonical_objects(r);seen=set(vals);adds=[v for v in canonical_objects(alt.get(r['SubjectEntity'],{})) if v not in seen];c['ObjectEntities']=vals+adds
   if adds:changes.append({'SubjectEntity':r['SubjectEntity'],'base_roster_size':len(vals),'additions':adds})
  out.append(c)
 path=a.output_dir/'predictions.jsonl';write_jsonl(path,out);report={'base':str(a.base),'alternate':str(a.alternate),'max_base_roster':a.max_base_roster,'changed_awards':len(changes),'changes':changes,'predictions':str(path),'predictions_sha256':hashlib.sha256(path.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
