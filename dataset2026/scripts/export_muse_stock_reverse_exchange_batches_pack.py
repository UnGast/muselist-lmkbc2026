#!/usr/bin/env python3
"""Export exchange-first historical rosters in small disjoint company batches."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
from export_muse_stock_reverse_exchange_roster_pack_v2 import EXCHANGES
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--batch-size',type=int,default=5);a=p.parse_args();companies=[r['SubjectEntity'] for r in read_jsonl(a.input) if r.get('Relation')=='companyTradesAtStockExchange'][:a.limit];out=[]
 for ei,exchange in enumerate(EXCHANGES,1):
  for bi,start in enumerate(range(0,len(companies),a.batch_size)):
   batch=companies[start:start+a.batch_size];system=("You are reconstructing one stock exchange's historical issuer/security roster from closed-book internal memory only. The relation includes former/delisted as well as current listings. No browsing, tools, retrieval, nationality inference, or fame guessing. From this small candidate batch, return only exact entities specifically remembered to have had a security listed or traded on the exact exchange. Include ordinary shares and ADR/GDR/depositary receipts; distinguish parents, successors, predecessors, subsidiaries, and similarly named firms. Preserve candidate spellings exactly. Return strict JSON only as {\"companies\":[\"candidate name\"]}; [] is valid. No explanation.");user=f"Exact exchange: {exchange}\nCandidate entities: {json.dumps(batch,ensure_ascii=False)}\nRecover the complete historical roster intersection for this batch."
   out.append({'request_id':f'stock-reverse-batch-{ei:03d}-{bi:02d}','row_index':ei,'sample_index':bi,'SubjectEntity':exchange,'exchange':exchange,'candidate_companies':batch,'Relation':'companyTradesAtStockExchange','variant':'reverse_exchange_small_batch','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train exchange-first historical issuer roster in disjoint small batches','companies':len(companies),'batch_size':a.batch_size,'exchanges':len(EXCHANGES),'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
