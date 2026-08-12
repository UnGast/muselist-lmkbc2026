#!/usr/bin/env python3
"""Export candidate-level exact-edition witness checks for award membership."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
VIEWS={'award_register':'official award-register chronologist','biographer':'senior biographical chronology editor','news_archive':'historical announcement archive curator'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--gate-pack',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();seen={};
 for r in read_jsonl(a.gate_pack):seen[(r['SubjectEntity'],r['candidate'])]=r
 out=[]
 for i,((award,candidate),src) in enumerate(seen.items(),1):
  for j,(view,role) in enumerate(VIEWS.items()):
   system=(f'You are an {role}. Work closed-book from internal memory only; no browsing, tools, retrieval, or external sources. Determine whether the exact candidate directly received the exact award. A valid positive answer requires a specifically remembered concrete edition witness: exact calendar year, season, or dated edition. Return strict JSON only as {{"received":true,"edition":"YEAR_OR_SEASON"}} or {{"received":false,"edition":null}}. Return false if you only recognize the person, infer plausibility, remember a nomination, a related award, a team containing them, an honorary association, or cannot supply a consistent edition. Do not guess a year.')
   messages=[{'role':'system','content':system},{'role':'user','content':f'Exact award: {award}\nExact candidate: {candidate}\nProvide the concrete edition witness.'}]
   out.append({'request_id':f'award-edition-witness-{i:03d}-{j}-{view}','row_index':src['row_index'],'candidate_index':src['candidate_index'],'sample_index':j,'SubjectEntity':award,'Relation':'awardWonBy','candidate':candidate,'gate_label':bool(src['gate_label']),'variant':view,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':1536,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'released-train candidate-level exact-edition witness gate','pairs':len(seen),'views':list(VIEWS),'requests':len(out),'prospective_policy':'accept iff at least 2 of 3 views return received=true and their normalized edition witness agrees','output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
