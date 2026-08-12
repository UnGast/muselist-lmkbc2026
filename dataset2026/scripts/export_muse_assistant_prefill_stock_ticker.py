#!/usr/bin/env python3
"""Export assistant-prefill company listing-code continuations."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
FORMATS={'traded_as':lambda s:f'company = {s}\ntraded_as = ','quote_header':lambda s:f'{s} | Quote | Exchange:TICKER = ','rdf_ticker':lambda s:f'<<{s}>> <primaryListingCode> "'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--variant',choices=tuple(FORMATS));p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='companyTradesAtStockExchange'];rows=rows[:a.limit] if a.limit else rows;out=[]
 formats={a.variant:FORMATS[a.variant]} if a.variant else FORMATS
 for i,row in enumerate(rows,1):
  s=str(row['SubjectEntity'])
  for j,(variant,maker) in enumerate(formats.items()):
   prefix=maker(s);system=("Continue the assistant's unfinished stock-listing record from internal memory only. No browsing, tools, search, explanation, exchange name, alternatives, or uncertainty. "
    "Emit exactly one primary quoted listing code including its exchange prefix or recognized market suffix, such as NASDAQ:MSFT, LSE:VOD, 7203.T, or 0700.HK. If delisted, use the last recalled primary quoted code. Do not emit prose.")
   user="Continue only the listing-code field already begun."
   out.append({'request_id':f'stock-ticker-prefill-{i:03d}-{j:02d}-{variant}','row_index':i,'sample_index':j,'SubjectEntity':s,'Relation':'companyTradesAtStockExchange','variant':variant,'assistant_prefill':prefix,'model':a.model,'temperature':0.0,'max_tokens':512,'prompt_sha256':hashlib.sha256((system+'\n'+user+'\n'+prefix).encode()).hexdigest(),'messages':[{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':prefix}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);m={'purpose':'Train-gated assistant-prefill stock ticker recall','input':str(a.input),'output':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'subjects':len(rows),'requests':len(out),'formats':list(formats),'model':a.model};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
