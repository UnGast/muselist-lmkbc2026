#!/usr/bin/env python3
"""Export award-title/candidate chronology facts without asking membership."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--gate-pack',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();seen={}
 for r in read_jsonl(a.gate_pack):seen[(r['SubjectEntity'],r['candidate'])]=r
 out=[]
 for i,((award,candidate),src) in enumerate(seen.items(),1):
  system=('You are a biographical and institutional chronology extractor. Work closed-book from internal memory only; no browsing, tools, retrieval, or external sources. Do not decide or discuss whether the candidate received the award. Return independent chronology facts only as strict JSON: {"candidate_birth_year":integer|null,"candidate_death_year":integer|null,"award_start_year":integer|null,"award_end_year":integer|null,"award_is_recurring":true|false|null}. For organizations or collectives, use founding and dissolution years in the birth/death fields. Do not guess unknown dates.')
  messages=[{'role':'system','content':system},{'role':'user','content':f'Exact candidate: {candidate}\nExact award or honor: {award}\nExtract chronology facts only; do not evaluate membership.'}]
  out.append({'request_id':f'award-temporal-{i:03d}','row_index':src['row_index'],'candidate_index':src['candidate_index'],'sample_index':0,'SubjectEntity':award,'Relation':'awardWonBy','candidate':candidate,'gate_label':bool(src['gate_label']),'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':1536,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'released-train target-membership-blind temporal eligibility gate','pairs':len(seen),'requests':len(out),'prospective_policy':'reject only if candidate death/dissolution precedes award start, or candidate birth/founding follows award end','output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
