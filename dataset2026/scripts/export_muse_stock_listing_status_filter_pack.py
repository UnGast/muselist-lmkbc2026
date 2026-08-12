#!/usr/bin/env python3
"""Export independent current/exact-entity checks for predicted stock listings."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import canonical_objects,read_jsonl,write_jsonl
VIEWS={'issuer_record':'Reconstruct the exchange issuer record under the exact entity name.','corporate_action':'Reconstruct acquisition, merger, privatization, bankruptcy, rename, or delisting events affecting this exact entity.','security_master':'Reconstruct the active security master entry and distinguish the company from parent, successor, predecessor, or subsidiary.'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=[];pair=0
 for i,r in enumerate((x for x in read_jsonl(a.predictions) if x.get('Relation')=='companyTradesAtStockExchange'),1):
  for exchange in canonical_objects(r):
   pair+=1
   for j,(view,instruction) in enumerate(VIEWS.items()):
    system=("Perform one isolated closed-book listing-status audit from internal memory only. No browsing, tools, retrieval, or outside facts. "+instruction+" Return strict JSON only as {\"verdict\":\"active_exact\"}, {\"verdict\":\"former_or_other_entity\"}, or {\"verdict\":\"unknown\"}. active_exact means this exact named entity itself has an active security on the proposed exchange. former_or_other_entity means the association is only historical/delisted/acquired or belongs to a parent, successor, predecessor, subsidiary, or similarly named entity. Prefer unknown to guessing. No explanation.")
    user=f"Exact entity: {r['SubjectEntity']}\nProposed exchange: {exchange}\nAudit this one entity-exchange pair."
    out.append({'request_id':f'stock-status-{pair:03d}-{view}','row_index':i,'pair_index':pair,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'companyTradesAtStockExchange','exchange':exchange,'view':view,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':3072,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train current exact-entity stock listing status audit','pairs':pair,'views':list(VIEWS),'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
