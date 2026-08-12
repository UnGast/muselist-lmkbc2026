#!/usr/bin/env python3
"""Replace empty final content with separately recovered trace JSON."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

def main():
 p=argparse.ArgumentParser();p.add_argument('--primary',type=Path,required=True);p.add_argument('--recovery',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();primary=read_jsonl(a.primary);recovered={str(r.get('source_request_id')):r for r in read_jsonl(a.recovery) if raw_content(r).strip()};out=[];used=[]
 for r in primary:
  if raw_content(r).strip():out.append(r);continue
  source=str(r.get('request_id'));rr=recovered.get(source)
  if rr is None:out.append(r);continue
  q=dict(r);q['raw']=raw_content(rr);q['trace_recovery_request_id']=rr.get('request_id');q['trace_recovery_applied']=True;out.append(q);used.append(source)
 if a.output.exists():raise SystemExit(f'Refusing to overwrite existing output: {a.output}')
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);report={'primary':str(a.primary),'primary_sha256':hashlib.sha256(a.primary.read_bytes()).hexdigest(),'recovery':str(a.recovery),'recovery_sha256':hashlib.sha256(a.recovery.read_bytes()).hexdigest(),'rows':len(out),'recovered':len(used),'still_empty':sum(not raw_content(r).strip() for r in out),'output':str(a.output),'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
