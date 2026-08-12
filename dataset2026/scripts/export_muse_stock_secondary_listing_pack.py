#!/usr/bin/env python3
"""Recall secondary exchange listings while excluding a known primary exchange."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import canonical_objects,read_jsonl,write_jsonl
SURFACES=('annual_report','market_data','security_master')
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();rows=[r for r in read_jsonl(a.base) if r.get('Relation')=='companyTradesAtStockExchange'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  s=r['SubjectEntity'];known=canonical_objects(r);excluded=known[0] if known else 'NONE'
  for j,surface in enumerate(SURFACES):
   cue={'annual_report':'the issuer annual report share-information table','market_data':'a market-data vendor roster of exchange-qualified tickers','security_master':'a security-master cross-listing/MIC record'}[surface]
   system='Use internal pretrained memory only. Recover one genuine additional public stock exchange on which this exact company had a direct ordinary-share listing, excluding the supplied known exchange. ADRs count only when directly exchange-listed; OTC quotation, indexes, private markets, and exchanges of subsidiaries do not. Return JSON only as {"ObjectEntities":["canonical exchange"]} or an empty list. No browsing, tools, prose, guesses, or repetition of the excluded exchange.';user=f'Exact company: {s}\nKnown/excluded exchange: {excluded}\nMemory surface: {cue}\nReturn at most one independently remembered secondary or historical direct listing exchange.';msgs=[{'role':'system','content':system},{'role':'user','content':user}]
   out.append({'request_id':f'stock-secondary-{i:03d}-{surface}','row_index':i,'sample_index':j,'SubjectEntity':s,'Relation':'companyTradesAtStockExchange','variant':surface,'excluded_exchange':excluded,'model':a.model,'temperature':0.0,'max_tokens':1536,'prompt_sha256':hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest(),'messages':msgs})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);a.output.with_suffix('.manifest.json').write_text(json.dumps({'subjects':len(rows),'surfaces':list(SURFACES),'requests':len(out),'model':a.model},indent=2)+'\n');print({'requests':len(out)})
if __name__=='__main__':main()
