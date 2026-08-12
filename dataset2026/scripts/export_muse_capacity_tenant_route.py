#!/usr/bin/env python3
"""Export tenant identity or tenant-mediated capacity packs."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
def raw(r):
 for k in ('raw','content','response','text'):
  if isinstance(r.get(k),str):return r[k]
 return ''
def last_json(s):
 dec=json.JSONDecoder();ans=None
 for i,c in enumerate(s):
  if c=='{':
   try:o,_=dec.raw_decode(s[i:]);ans=o if isinstance(o,dict) else ans
   except:pass
 return ans or {}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=['tenant','capacity'],required=True);p.add_argument('--tenant-responses',type=Path);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r['Relation']=='hasCapacity'][:a.limit];tenants={}
 if a.tenant_responses:
  for r in read_jsonl(a.tenant_responses):
   o=last_json(raw(r));t=o.get('tenant')
   if isinstance(t,str) and t.strip() and t.casefold()!='null':tenants[r['SubjectEntity']]=t.strip()
 out=[]
 for i,r in enumerate(rows,1):
  s=r['SubjectEntity']
  if a.stage=='tenant':
   system='Resolve venue identity without recalling or mentioning capacity. Use internal memory only; no tools or browsing. Return JSON only: {"tenant":"canonical primary home team, club, institution, or null","sport":"canonical sport or null"}.'
   user=f'Exact venue: {s}\nIdentify its best-known primary tenant/home organization and sport. Do not state any capacity.'
  else:
   t=tenants.get(s,'unknown tenant')
   system='You reconstruct an exact stadium fact from a team or institution home-ground record. Use internal memory only; no tools or browsing. Return JSON only: {"ObjectEntities":["capacity"]}. Return [] if not specifically remembered.'
   user=f'Primary tenant/home organization: {t}\nExact home venue: {s}\nRelation: hasCapacity\nFrom the tenant or team record, return the standard maximum spectator capacity of this exact venue. Digits only; no estimates, ranges, attendance records, or nearby venues.'
  out.append({'request_id':f'{a.stage}-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'hasCapacity','variant':a.stage,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':512,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 write_jsonl(a.output,out);print(json.dumps({'stage':a.stage,'requests':len(out),'tenants':len(tenants),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()
