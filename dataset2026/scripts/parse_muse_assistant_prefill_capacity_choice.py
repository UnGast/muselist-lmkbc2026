#!/usr/bin/env python3
"""Parse assistant-prefill capacity choices, constrained to supplied candidates."""
from __future__ import annotations
import argparse,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def norm(v):
 try:return str(int(float(str(v).replace(',',''))))
 except:return ''
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=[]
 for r in read_jsonl(a.responses):
  allowed={norm(v):str(v) for v in r['candidate_values']};found=[]
  for x in re.findall(r'(?<![\w.])\d[\d,]*(?![\w.])',raw_content(r)):
   n=norm(x)
   if n in allowed:found=[allowed[n]];break
  c=dict(r);c['parsed']=found;out.append(c)
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'responses':len(out),'output':str(a.output)},indent=2))
if __name__=='__main__':main()
