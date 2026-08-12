#!/usr/bin/env python3
"""Recall a death-place object QID directly, then decode valid QIDs to labels."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
QID=re.compile(r'^\s*(Q[1-9]\d{0,11})\s*$')
def main():
 p=argparse.ArgumentParser();p.add_argument('--subjects-from',type=Path);p.add_argument('--qid-responses',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();out=[]
 if a.qid_responses:
  for i,r in enumerate(read_jsonl(a.qid_responses),1):
   m=QID.fullmatch(raw_content(r));
   if not m:continue
   qid=m.group(1);prefix=f'WIKIDATA ENTITY EXPORT\nid\tinstance_type\tlabel_en\n{qid}\tmunicipality\t';system='Continue this cached Wikidata entity export from internal pretrained memory. Emit only the exact current English label of the municipality entity whose QID is shown, or UNKNOWN if not specifically remembered. No browsing, tools, prose, aliases, country, region, or alternatives.';msgs=[{'role':'system','content':system},{'role':'user','content':'Complete only label_en.'},{'role':'assistant','content':prefix}]
   out.append({'request_id':f'death-p20-label-{i:03d}','row_index':r['row_index'],'sample_index':0,'SubjectEntity':r['SubjectEntity'],'Relation':'personHasCityOfDeath','qid':qid,'assistant_prefill':prefix,'model':a.model,'temperature':0.0,'max_tokens':1024,'prompt_sha256':hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest(),'messages':msgs})
 else:
  rows=[r for r in read_jsonl(a.subjects_from) if r.get('Relation')=='personHasCityOfDeath'][:a.limit]
  for i,r in enumerate(rows,1):
   s=r['SubjectEntity'];prefix=f'# exact subject label: "{s}"@en\nwd:SUBJECT wdt:P20 wd:';system='Continue exactly one cached Wikidata RDF object identifier from internal pretrained memory. P20 is place of death. Emit only the object entity ID in Q<number> form, or UNKNOWN if this exact subject-to-object statement is not specifically remembered. Do not infer from residence, birthplace, nationality, burial, career, or hospital. No browsing, tools, prose, or placeholder IDs.';msgs=[{'role':'system','content':system},{'role':'user','content':'Complete only the P20 object QID.'},{'role':'assistant','content':prefix}]
   out.append({'request_id':f'death-p20-qid-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'personHasCityOfDeath','assistant_prefill':prefix,'model':a.model,'temperature':0.0,'max_tokens':1024,'prompt_sha256':hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest(),'messages':msgs})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print({'requests':len(out)})
if __name__=='__main__':main()
