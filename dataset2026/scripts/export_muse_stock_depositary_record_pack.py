#!/usr/bin/env python3
"""Export depositary-receipt and cross-border listing records."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='companyTradesAtStockExchange'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  s=str(r['SubjectEntity']);system=("Reconstruct a company's depositary-receipt and cross-border security record from closed-book internal memory only. No browsing, tools, retrieval, or outside facts. Do not guess from nationality or size. Return strict JSON only with keys home_security, depositary_receipts, former_cross_listings. home_security is {ticker,exchange,status} or null. depositary_receipts and former_cross_listings are lists of {ticker,exchange,status}, with status one of active, delisted, acquired, unknown. Include only specifically remembered securities and use canonical exchange names. This is an intermediate record; no explanation.");user=f"Exact company/entity: {s}\nRecover its ordinary-share and ADR/GDR/cross-listing security records, including historical status when remembered."
  out.append({'request_id':f'stock-depositary-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'companyTradesAtStockExchange','variant':'depositary_record','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train depositary/cross-border stock security records','subjects':len(rows),'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
