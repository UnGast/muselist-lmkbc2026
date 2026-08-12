#!/usr/bin/env python3
"""Export exact-scope checks for award candidates newly added by a component."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import canonical_objects, normalize_string, read_jsonl, write_jsonl

VIEWS = {
 "official_roster": "Reconstruct the official recipient roster or membership roll for the exact named honor and test literal inclusion.",
 "nearest_confusion": "First identify the nearest confusable award, category, gender division, class, edition, nominee list, or presenting body, then decide whether the candidate belongs to that instead of the exact named honor.",
 "citation_record": "Reconstruct a concrete award citation, official title line, or recipient-list row pairing this candidate with the exact honor; do not accept fame or thematic fit.",
}

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--alternate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args()
 base={r['SubjectEntity']:{normalize_string(v) for v in canonical_objects(r)} for r in read_jsonl(a.base) if r.get('Relation')=='awardWonBy'}
 req=[];pair=0
 for row_index,row in enumerate((r for r in read_jsonl(a.alternate) if r.get('Relation')=='awardWonBy'),1):
  subject=str(row['SubjectEntity'])
  for candidate in canonical_objects(row):
   if normalize_string(candidate) in base.get(subject,set()):continue
   pair+=1
   for sample_index,(view,instruction) in enumerate(VIEWS.items()):
    system=("You are an exact-scope award archivist performing one isolated closed-book record check. Use internal memory only; no browsing, retrieval, tools, or outside facts. "+instruction+" Return strict JSON only as {\"verdict\":\"exact\"}, {\"verdict\":\"confusable\"}, or {\"verdict\":\"unknown\"}. exact means a specifically remembered direct recipient of the exact named honor. confusable means a related but different record, nominee, presenter, juror, or other false association. Prefer unknown to guessing.")
    user=f"Exact award or honor: {subject}\nProposed direct recipient: {candidate}\nCheck only this pair through the assigned record path."
    req.append({'request_id':f'award-scope-{pair:03d}-{view}','row_index':row_index,'pair_index':pair,'sample_index':sample_index,'SubjectEntity':subject,'Relation':'awardWonBy','candidate':candidate,'view':view,'model':a.model,'temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,req);digest=hashlib.sha256(a.output.read_bytes()).hexdigest();manifest={'purpose':'Released-train exact-scope filtering of geographic award additions','base':str(a.base),'alternate':str(a.alternate),'candidate_pairs':pair,'views':list(VIEWS),'requests':len(req),'output_sha256':digest};a.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
