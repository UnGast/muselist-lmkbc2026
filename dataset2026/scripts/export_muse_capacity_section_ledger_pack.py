#!/usr/bin/env python3
"""Export structural stand/section ledgers and their capacity sums."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def parse(t):
 try:return json.loads(t)
 except Exception:
  try:return json.loads(t[t.find('{'):t.rfind('}')+1])
  except Exception:return {}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=['ledger','sum'],required=True);p.add_argument('--ledger-responses',type=Path);p.add_argument('--limit',type=int,default=20);a=p.parse_args();out=[]
 if a.stage=='ledger':
  rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'][:a.limit]
  for i,r in enumerate(rows,1):
   s=str(r['SubjectEntity']);system=("Reconstruct the physical permanent seating ledger of an exact venue from internal memory only. Do not state or estimate the venue's total capacity. No browsing, tools, retrieval, or generic venue assumptions. Return strict JSON only with keys canonical_venue, configuration, sections, where sections is a list of remembered named stands/tribunes/tiers or coherent seating blocks, each with seats as an integer or null. Omit invented sections; use an empty list if the physical layout is not specifically remembered.");user=f"Exact venue: {s}\nReconstruct only its permanent seating-section ledger, never the total."
   out.append({'request_id':f'capacity-ledger-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'hasCapacity','variant':'section_ledger','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 else:
  for r in read_jsonl(a.ledger_responses):
   ledger=parse(raw_content(r));s=str(r['SubjectEntity']);system=("Compute a venue's maximum permanent spectator capacity from a supplied closed-book seating ledger. First reject internally inconsistent or invented-looking ledgers. Return JSON only as {\"ObjectEntities\":[\"integer\"]}. Sum seats only when the listed blocks form a coherent complete permanent configuration for the exact venue; otherwise return an empty list. Do not import an independently remembered total, estimate missing blocks, round, or include temporary seating.");user=f"Exact venue: {s}\nSaved seating ledger: {json.dumps(ledger,ensure_ascii=False,sort_keys=True)}\nReturn the exact structural sum only if complete and coherent."
   out.append({'request_id':r['request_id'].replace('ledger','ledger-sum'),'row_index':r['row_index'],'sample_index':0,'SubjectEntity':s,'Relation':'hasCapacity','variant':'section_ledger_sum','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':2048,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':f'Released-train capacity section {a.stage}','requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
