#!/usr/bin/env python3
"""Export one closed-book request per award edition/year."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path

def read(p):
 with p.open() as f:return [json.loads(x) for x in f if x.strip()]
def write(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--start-year',type=int,default=2000);p.add_argument('--end-year',type=int,default=2025);a=p.parse_args();rows=[]
 awards=[r for r in read(a.input) if r['Relation']=='awardWonBy']
 for i,r in enumerate(awards):
  for year in range(a.start_year,a.end_year+1):
   prompt=f'''Exact award: {r["SubjectEntity"]}\nExact edition year: {year}\n\nReconstruct only the direct recipient or recipients of this exact award in this exact year. Treat this as one isolated official-register lookup from internal memory. If the award was not given that year, the year is outside its existence, or you cannot specifically remember the recipient, return an empty array. Never substitute a related award, nominee, presenter, officeholder, or recipient from another year. Use canonical concise entity names.''' 
   rows.append({'request_id':f'{i+1:05d}-{year}-award-single-edition','row_index':i+1,'sample_index':year-a.start_year,'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','variant':'single_edition','edition_year':year,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':512,'messages':[{'role':'system','content':'You are the specialist registrar for the exact award named by the user. Accuracy is critical. Work closed-book from internal model memory only; do not browse, retrieve, or use tools. Return JSON only with schema {"ObjectEntities":["recipient"]}. The array may contain multiple recipients for a jointly awarded edition.'},{'role':'user','content':prompt}]})
 write(a.output,rows);sha=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'input':str(a.input),'output':str(a.output),'start_year':a.start_year,'end_year':a.end_year,'award_rows':len(awards),'requests':len(rows),'sha256':sha,'mechanism':'one independent model call per exact award-year; no labels or external facts'};(a.output.with_suffix('.manifest.json')).write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
