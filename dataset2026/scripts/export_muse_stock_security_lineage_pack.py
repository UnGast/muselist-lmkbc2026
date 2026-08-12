#!/usr/bin/env python3
"""Export complete historical security-lineage records for stock exchange recall."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='companyTradesAtStockExchange'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  s=str(r['SubjectEntity']);system=("Reconstruct the complete historical security lineage of an exact company/entity from closed-book internal memory only. The target relation includes former as well as current stock-exchange listings. No browsing, tools, retrieval, or guessing from nationality. Silently trace IPO, ticker/name changes, dual listings, depositary receipts, acquisitions, privatization, bankruptcy, and delisting. Keep the exact entity distinct from unrelated parents/subsidiaries and similarly named firms. Return strict JSON only as {\"securities\":[{\"entity_name\":\"...\",\"ticker\":\"...\",\"exchange\":\"canonical exchange name\",\"era\":\"...\",\"status\":\"active|former\"}]}. Include only specifically remembered records; [] is valid. No explanation.");user=f"Exact entity: {s}\nRecover every specifically remembered current or former exchange-hosted security in its corporate lineage."
  out.append({'request_id':f'stock-lineage-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'companyTradesAtStockExchange','variant':'security_lineage','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train complete historical security lineage','subjects':len(rows),'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
