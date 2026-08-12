#!/usr/bin/env python3
"""Apply the frozen coverage-qualified Wikipedia award-list replacement."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import canonical_objects,read_jsonl,write_jsonl
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--wikipedia',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--threshold',type=float,default=.95);a=ap.parse_args();base=[r for r in read_jsonl(a.base) if r.get('Relation')=='awardWonBy'];wiki={r['SubjectEntity']:[str(v) for v in canonical_objects(r)] for r in read_jsonl(a.wikipedia) if r.get('Relation')=='awardWonBy'};out=[];changes=[]
 for r in base:
  old=[str(v) for v in canonical_objects(r)];alt=wiki.get(r['SubjectEntity'],[]);ratio=len(alt)/max(1,len(old));new=alt if alt and ratio>=a.threshold else old;out.append({'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','ObjectEntities':new})
  if new!=old:changes.append({'SubjectEntity':r['SubjectEntity'],'base_count':len(old),'wikipedia_count':len(alt),'coverage_ratio':ratio})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);report={'policy':{'mode':'replace_if_wikipedia_nonempty_and_count_ratio_at_least','threshold':a.threshold},'base':str(a.base),'base_sha256':sha(a.base),'wikipedia':str(a.wikipedia),'wikipedia_sha256':sha(a.wikipedia),'output':str(a.output),'output_sha256':sha(a.output),'rows':len(out),'changed_rows':len(changes),'changes':changes};rp=a.output.with_suffix('.policy_report.json');rp.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
