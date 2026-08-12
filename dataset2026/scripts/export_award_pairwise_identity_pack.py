#!/usr/bin/env python3
"""Export isolated identity checks for lexically plausible within-row name pairs."""
from __future__ import annotations
import argparse,hashlib,json
from difflib import SequenceMatcher
from pathlib import Path
from lmkbc_utils import canonical_objects,normalize_string,read_jsonl,write_jsonl
VIEWS={
 'authority':'bibliographic authority-control specialist',
 'biographer':'senior biographical fact checker',
 'entity_graph':'knowledge-graph entity-resolution curator',
}
def toks(v):return normalize_string(v).split()
def plausible(a,b):
 x,y=toks(a),toks(b)
 if not x or not y:return False
 sx,sy=set(x),set(y)
 subset=sx<sy or sy<sx
 endpoint=len(x)>=2 and len(y)>=2 and x[0]==y[0] and x[-1]==y[-1]
 surname=x[-1]==y[-1] and SequenceMatcher(None,' '.join(x),' '.join(y)).ratio()>=0.58
 return subset or endpoint or surname
def main():
 p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();out=[];pairs=0
 for ri,row in enumerate(read_jsonl(a.predictions),1):
  if row.get('Relation')!='awardWonBy':continue
  vals=canonical_objects(row)
  for i in range(len(vals)):
   for j in range(i+1,len(vals)):
    if not plausible(vals[i],vals[j]):continue
    pairs+=1
    for vi,(view,expert) in enumerate(VIEWS.items()):
     system=(f'Act as a {expert}. Decide whether two exact name strings denote the identical real person or entity. '
      'This is pure identity resolution: ignore award membership, correctness, fame, occupation, nationality, and plausibility. '
      'Account for initials, middle-name expansion, titles, married names, transliteration, diacritics, regnal names, and common aliases. '
      'Do not merge relatives, namesakes, or distinct people sharing a surname. Return JSON only as {"same_entity":true|false}. '
      'Use true only when specifically confident.')
     user=f'Name A: {vals[i]}\nName B: {vals[j]}';msgs=[{'role':'system','content':system},{'role':'user','content':user}]
     out.append({'request_id':f'award-pairwise-{ri:03d}-{i:03d}-{j:03d}-{view}','SubjectEntity':row['SubjectEntity'],'Relation':'awardWonBy','index_a':i,'index_b':j,'name_a':vals[i],'name_b':vals[j],'variant':view,'sample_index':vi,'model':a.model,'temperature':0.0,'max_tokens':1024,'prompt_sha256':hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest(),'messages':msgs})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'isolated pairwise identity checks for lexical alias candidates on released train','pairs':pairs,'views':list(VIEWS),'requests':len(out),'prospective_policy':'merge pair iff at least 2 of 3 isolated identity views return same_entity true; retain lower index','output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
