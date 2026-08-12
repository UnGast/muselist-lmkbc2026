#!/usr/bin/env python3
"""Export venue registry identity records without capacity answers."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  s=str(r['SubjectEntity']);system=("Resolve the exact venue into a closed-book registry identity without stating, estimating, or reasoning about capacity. Use internal memory only; no browsing, tools, retrieval, or outside facts. Return strict JSON only with keys canonical_name, municipality, country, venue_type, primary_tenant, former_names, sponsor_names, configuration. Use null or [] when not specifically remembered. Configuration should identify permanent stadium/arena/field versus temporary/event layout, but must not contain any number.");user=f"Venue label: {s}\nProduce only the non-numeric registry identity record."
  out.append({'request_id':f'capacity-registry-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'hasCapacity','variant':'registry_identity','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':2048,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train venue registry identity without capacity','subjects':len(rows),'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
