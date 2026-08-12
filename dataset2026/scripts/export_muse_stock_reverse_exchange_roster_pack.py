#!/usr/bin/env python3
"""Export exchange-first historical issuer roster probes over a company batch."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
EXCHANGES=['New York Stock Exchange','Nasdaq','London Stock Exchange','Tokyo Stock Exchange','Nagoya Stock Exchange','Fukuoka Stock Exchange','Hong Kong Stock Exchange','Australian Securities Exchange','Toronto Stock Exchange','Euronext Paris','Amsterdam Stock Exchange','Frankfurt Stock Exchange','OTC Markets Group','Indonesia Stock Exchange','Korea Exchange (Kosdaq)','Korean Stock Exchange','Santiago Stock Exchange','Swiss Stock Exchange','Italian Stock Exchange','Bombay Stock Exchange','National Stock Exchange of India','Shanghai Stock Exchange','Singapore Stock Exchange','Taiwan Stock Exchange','Tel Aviv Stock Exchange','Moscow Exchange','Warsaw Stock Exchange','Prague Stock Exchange']
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();companies=[r['SubjectEntity'] for r in read_jsonl(a.input) if r.get('Relation')=='companyTradesAtStockExchange'][:a.limit];out=[]
 for i,exchange in enumerate(EXCHANGES,1):
  system=("You are reconstructing one stock exchange's historical issuer/security roster from closed-book internal memory only. The relation includes former/delisted as well as current listings. No browsing, tools, retrieval, nationality inference, or fame guessing. From the supplied candidate company names, return only exact entities specifically remembered to have had a security listed or traded on the exact named exchange. Include ordinary shares and ADR/GDR/depositary receipts; distinguish parents, successors, predecessors, subsidiaries, and similarly named firms. Preserve candidate spellings exactly. Return strict JSON only as {\"companies\":[\"candidate name\"]}; [] is valid. No explanation.")
  user=f"Exact exchange: {exchange}\nCandidate entities: {json.dumps(companies,ensure_ascii=False)}\nRecover the historical issuer roster intersection."
  out.append({'request_id':f'stock-reverse-exchange-{i:03d}','row_index':i,'sample_index':0,'exchange':exchange,'candidate_companies':companies,'Relation':'companyTradesAtStockExchange','variant':'reverse_exchange_roster','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train exchange-first historical issuer roster','companies':len(companies),'exchanges':len(EXCHANGES),'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
