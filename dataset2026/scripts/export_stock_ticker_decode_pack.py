#!/usr/bin/env python3
"""Parse recalled ticker codes and export code-only canonical exchange decoding."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def code(text):
 cleaned=text.strip().strip('`"')
 t=cleaned.splitlines()[0].strip() if cleaned else ''
 t=re.split(r'[";,}\]]',t,maxsplit=1)[0].strip();return t[:64] if re.search(r'[A-Za-z0-9]',t) else ''
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();out=[]
 for r in read_jsonl(a.responses):
  ticker=code(raw_content(r));system=('Decode a quoted security listing code to its canonical stock exchange using internal knowledge only. No browsing, tools, company inference, prose, or alternatives. Return JSON only as {"ObjectEntities":["canonical exchange"]}; return [] if the code has no recognized exchange prefix/suffix.')
  user=f'Listing code only: {ticker}'
  c=dict(r);c['request_id']=str(r['request_id'])+'-decode';c['ticker_code']=ticker;c['messages']=[{'role':'system','content':system},{'role':'user','content':user}];c['max_tokens']=512;c['prompt_sha256']=hashlib.sha256((system+'\n'+user).encode()).hexdigest();out.append(c)
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);m={'purpose':'Code-only canonical exchange decode','responses':str(a.responses),'output':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'requests':len(out),'nonempty_codes':sum(bool(r['ticker_code']) for r in out),'model':a.model};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
