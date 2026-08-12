#!/usr/bin/env python3
"""Export assistant-prefill verification of existing death-city claims."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl

FORMATS={
 'audit_tsv':lambda s,c:f"person\tclaimed_death_city\tverdict\n{s}\t{c}\t",
 'rdf_truth':lambda s,c:f'<<{s}>> <placeOfDeath> <<{c}>> .\nclaim_status: ',
 'biography_check':lambda s,c:f"Biography fact audit\nPerson: {s}\nClaim: died in {c}\nVerdict: ",
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=0);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args()
 inputs={(r['SubjectEntity'],r['Relation']) for r in read_jsonl(a.input) if r.get('Relation')=='personHasCityOfDeath'}
 rows=[r for r in read_jsonl(a.base) if r.get('Relation')=='personHasCityOfDeath' and (r['SubjectEntity'],r['Relation']) in inputs and len(r.get('ObjectEntities',[]))==1]
 if a.limit:rows=rows[:a.limit]
 out=[]
 for i,row in enumerate(rows,1):
  s=str(row['SubjectEntity']);c=str(row['ObjectEntities'][0])
  for j,(variant,maker) in enumerate(FORMATS.items()):
   prefix=maker(s,c);system=("Complete the assistant's unfinished closed-book biographical claim audit from internal memory only. No browsing, tools, search, explanation, or alternative cities. "
    "Emit exactly one lowercase token: confirmed if this exact person is remembered to have died in this exact municipality; contradicted if the person is living, died elsewhere, or the claim is likely a birthplace/residence/burial/career confusion; unknown if memory cannot adjudicate.")
   user="Complete only the verdict already begun in the assistant record."
   out.append({'request_id':f'death-claim-prefill-{i:03d}-{j:02d}-{variant}','row_index':i,'sample_index':j,'SubjectEntity':s,'Relation':'personHasCityOfDeath','candidate':c,'variant':variant,'assistant_prefill':prefix,'model':a.model,'temperature':0.0,'max_tokens':512,'prompt_sha256':hashlib.sha256((system+'\n'+user+'\n'+prefix).encode()).hexdigest(),'messages':[{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':prefix}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);m={'purpose':'Released-train assistant-prefill death-claim verifier','input':str(a.input),'base':str(a.base),'output':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'claims':len(rows),'requests':len(out),'formats':list(FORMATS),'model':a.model};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
