#!/usr/bin/env python3
from __future__ import annotations
import argparse,re,json
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def main():
 ap=argparse.ArgumentParser();ap.add_argument('responses',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=[]
 for r in read_jsonl(a.responses):
  raw=raw_content(r).strip();m=re.fullmatch(r'\s*([1-9][0-9]*)\s*',raw);v=[m.group(1)] if m else []
  out.append({'SubjectEntity':r['SubjectEntity'],'Relation':'hasCapacity','ObjectEntities':v})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'rows':len(out),'nonempty':sum(bool(x['ObjectEntities']) for x in out)},indent=2))
if __name__=='__main__':main()
