#!/usr/bin/env python3
"""Export assistant-prefill choice among pre-generated numeric capacity candidates."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl

FORMATS={
 'venue_record':lambda s,c:f"venue = {s}\ncandidate_capacities = {', '.join(c)}\nselected_capacity = ",
 'rdf_choice':lambda s,c:f'<<{s}>> <candidateCapacity> [{", ".join(c)}] .\n<<{s}>> <officialCapacity> ',
 'catalogue_cell':lambda s,c:f"venue\tcandidates\tofficial_capacity\n{s}\t{'|'.join(c)}\t",
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--candidates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=0);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();keys={(r['SubjectEntity'],r['Relation']) for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'};rows=[r for r in read_jsonl(a.candidates) if (r['SubjectEntity'],r['Relation']) in keys and len(r.get('ObjectEntities',[]))>=2];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,row in enumerate(rows,1):
  s=str(row['SubjectEntity']);c=[str(v) for v in row['ObjectEntities']]
  for j,(variant,maker) in enumerate(FORMATS.items()):
   prefix=maker(s,c);system=("Complete the assistant's unfinished venue-capacity record from internal memory only. No browsing, tools, search, explanation, arithmetic transformations, or new numbers. "
    "Emit exactly one candidate integer already present in candidate_capacities that is most likely the official maximum spectator capacity. Do not abstain.")
   user="Continue only the final capacity field already begun."
   out.append({'request_id':f'capacity-choice-prefill-{i:03d}-{j:02d}-{variant}','row_index':i,'sample_index':j,'SubjectEntity':s,'Relation':'hasCapacity','variant':variant,'candidate_values':c,'assistant_prefill':prefix,'model':a.model,'temperature':0.0,'max_tokens':512,'prompt_sha256':hashlib.sha256((system+'\n'+user+'\n'+prefix).encode()).hexdigest(),'messages':[{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':prefix}]})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);m={'purpose':'Train-gated assistant-prefill capacity candidate choice','input':str(a.input),'candidates':str(a.candidates),'output':str(a.output),'sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),'subjects':len(rows),'requests':len(out),'formats':list(FORMATS),'model':a.model};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
