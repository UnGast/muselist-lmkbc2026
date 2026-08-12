#!/usr/bin/env python3
"""Export atomic company-exchange historical checks for base-empty rows."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import canonical_objects,read_jsonl,write_jsonl
from export_muse_stock_reverse_exchange_roster_pack_v2 import EXCHANGES
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=[r for r in read_jsonl(a.base) if r.get('Relation')=='companyTradesAtStockExchange' and not canonical_objects(r)];out=[];pair=0
 for i,r in enumerate(rows,1):
  for exchange in EXCHANGES:
   pair+=1;system=("Check one atomic historical security-membership claim from closed-book internal memory only. The relation includes former/delisted and current listings, ordinary shares and ADR/GDR/depositary receipts. No browsing, tools, retrieval, nationality inference, or guessing. Distinguish exact entity from parent, successor, predecessor, subsidiary, or namesake. Return strict JSON only as {\"verdict\":\"listed\"}, {\"verdict\":\"not_listed\"}, or {\"verdict\":\"unknown\"}. Use listed only for a specifically remembered issuer/security record on the exact exchange, including a remembered former listing. No explanation.");user=f"Exact entity: {r['SubjectEntity']}\nExact exchange: {exchange}\nWas this exact entity's security ever listed or traded there?"
   out.append({'request_id':f'stock-atomic-empty-{pair:03d}','row_index':i,'pair_index':pair,'sample_index':0,'SubjectEntity':r['SubjectEntity'],'Relation':'companyTradesAtStockExchange','exchange':exchange,'variant':'atomic_reverse_empty','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':2048,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train atomic historical exchange checks on support-2 empty rows','empty_subjects':len(rows),'exchanges':len(EXCHANGES),'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
