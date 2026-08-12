#!/usr/bin/env python3
"""Export issuer/edition checksum records for geographic award additions."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import canonical_objects,normalize_string,read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--alternate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();base={r['SubjectEntity']:{normalize_string(v) for v in canonical_objects(r)} for r in read_jsonl(a.base) if r.get('Relation')=='awardWonBy'};req=[];pair=0
 for row_index,row in enumerate((r for r in read_jsonl(a.alternate) if r.get('Relation')=='awardWonBy'),1):
  subject=str(row['SubjectEntity'])
  for candidate in canonical_objects(row):
   if normalize_string(candidate) in base.get(subject,set()):continue
   pair+=1
   system=("Reconstruct one closed-book award database record from internal memory only. Do not judge a supplied claim true or false and do not use browsing, tools, or retrieval. Independently identify (1) the exact issuing organization for the named honor and (2) the specific edition/year/category in which the proposed person or entity is associated with it. Return strict JSON only with keys issuer, edition_or_category, association, where association is exactly recipient, different_award_or_role, or unknown. Use recipient only if both identifiers form one coherent remembered record for the exact named honor; otherwise use different_award_or_role or unknown. No explanation.")
   user=f"Named honor: {subject}\nProposed name: {candidate}\nReconstruct the issuer and edition/category record."
   req.append({'request_id':f'award-checksum-{pair:03d}','row_index':row_index,'pair_index':pair,'sample_index':0,'SubjectEntity':subject,'Relation':'awardWonBy','candidate':candidate,'model':a.model,'temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,req);digest=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train issuer/edition checksum for geographic award additions','pairs':pair,'requests':len(req),'output_sha256':digest};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
