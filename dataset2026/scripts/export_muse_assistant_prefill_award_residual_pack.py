#!/usr/bin/env python3
"""Continue an assistant-side award ledger after existing candidate recipients."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args()
 base={(r['SubjectEntity'],r['Relation']):r.get('ObjectEntities',[]) for r in read_jsonl(a.base)}
 rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy']; rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,row in enumerate(rows,1):
  subject=str(row['SubjectEntity']);known=[str(v) for v in base.get((subject,'awardWonBy'),[])]
  prefix=f"== {subject}: Recipients ==\n"+''.join(f"* {v}\n" for v in known)+"* "
  system=("Continue the assistant's unfinished award-recipient archive from internal memory only. No browsing, tools, search, explanation, nominees, presenters, jurors, related awards, or placeholders. "
          "The bullets already written are candidate recipients and must not be repeated. Continue with only additional entities that directly received this exact named award. Stop when no further distinct recipient is strongly remembered.")
  user=f"Exact award: {subject}\nContinue the existing assistant-side ledger at its final empty bullet. Do not restart or repeat earlier entries."
  out.append({'request_id':f'award-residual-prefill-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':subject,'Relation':'awardWonBy','variant':'wikitext_residual_prefill','existing_count':len(known),'assistant_prefill':prefix,'model':a.model,'temperature':0.0,'max_tokens':4096,'prompt_sha256':hashlib.sha256((system+'\n'+user+'\n'+prefix).encode()).hexdigest(),'messages':[{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':prefix}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);m={'purpose':'Train-gated assistant-prefill residual award recall','input':str(a.input),'base':str(a.base),'output':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'subjects':len(rows),'requests':len(out),'model':a.model};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
