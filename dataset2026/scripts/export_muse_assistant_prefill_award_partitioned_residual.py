#!/usr/bin/env python3
"""Export alphabet-partitioned assistant-side residual award ledgers."""
from __future__ import annotations
import argparse,hashlib,json,string
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl

PARTS=[('A-E',set('ABCDE')),('F-J',set('FGHIJ')),('K-O',set('KLMNO')),('P-T',set('PQRST')),('U-Z',set('UVWXYZ'))]
def initial(v):
 for ch in v.strip().upper():
  if ch in string.ascii_uppercase:return ch
 return ''
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args()
 base={(r['SubjectEntity'],r['Relation']):[str(v) for v in r.get('ObjectEntities',[])] for r in read_jsonl(a.base)};rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,row in enumerate(rows,1):
  s=str(row['SubjectEntity']);known=base.get((s,'awardWonBy'),[])
  for j,(part,letters) in enumerate(PARTS):
   subset=[v for v in known if initial(v) in letters];prefix=f"== {s}: Recipients whose names begin {part} ==\n"+''.join(f'* {v}\n' for v in subset)+'* '
   system=("Continue the assistant's unfinished alphabet-partitioned award archive from internal memory only. No browsing, tools, search, explanation, nominees, presenters, jurors, related awards, or placeholders. "
    f"Every new direct recipient's commonly written name must begin with one of {''.join(sorted(letters))}. Do not repeat existing bullets. Stop when no further matching recipient is strongly remembered.")
   user=f"Exact award: {s}\nName partition: {part}\nContinue only the final empty bullet."
   out.append({'request_id':f'award-partition-prefill-{i:03d}-{j:02d}-{part}','row_index':i,'sample_index':j,'SubjectEntity':s,'Relation':'awardWonBy','variant':part,'allowed_initials':''.join(sorted(letters)),'assistant_prefill':prefix,'model':a.model,'temperature':0.0,'max_tokens':4096,'prompt_sha256':hashlib.sha256((system+'\n'+user+'\n'+prefix).encode()).hexdigest(),'messages':[{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':prefix}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);m={'purpose':'Train-gated alphabet-partitioned assistant-prefill award residual','input':str(a.input),'base':str(a.base),'output':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'subjects':len(rows),'requests':len(out),'partitions':[x[0] for x in PARTS],'model':a.model};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
