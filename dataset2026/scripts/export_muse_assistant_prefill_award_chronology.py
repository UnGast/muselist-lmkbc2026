#!/usr/bin/env python3
"""Export assistant-prefill chronological award ledgers by fixed time partition."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl

PARTS=[('pre1950','before 1950'),('1950_1979','from 1950 through 1979'),('1980_1999','from 1980 through 1999'),('2000_2009','from 2000 through 2009'),('2010_2019','from 2010 through 2019'),('2020_plus','from 2020 onward')]
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,row in enumerate(rows,1):
  s=str(row['SubjectEntity'])
  for j,(part,span) in enumerate(PARTS):
   prefix=f"== {s}: Recipient chronology {span} ==\nyear\trecipient\n"
   system=("Continue the assistant's unfinished chronological award archive from internal memory only. No browsing, tools, search, explanation, nominees, presenters, jurors, related awards, or placeholders. "
    f"Emit only year-tab-recipient rows for direct recipients whose award year was {span}. Use four-digit years. Stop when no further matching recipient is strongly remembered.")
   user=f"Exact award: {s}\nTime partition: {span}\nContinue the assistant table without a heading."
   out.append({'request_id':f'award-chronology-prefill-{i:03d}-{j:02d}-{part}','row_index':i,'sample_index':j,'SubjectEntity':s,'Relation':'awardWonBy','variant':part,'time_span':span,'assistant_prefill':prefix,'model':a.model,'temperature':0.0,'max_tokens':4096,'prompt_sha256':hashlib.sha256((system+'\n'+user+'\n'+prefix).encode()).hexdigest(),'messages':[{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':prefix}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);m={'purpose':'Train-gated assistant-prefill award chronology','input':str(a.input),'output':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'subjects':len(rows),'requests':len(out),'partitions':[x[0] for x in PARTS],'model':a.model};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
