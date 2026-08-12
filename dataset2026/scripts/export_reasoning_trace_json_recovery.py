#!/usr/bin/env python3
"""Recover strict JSON from saved responses whose final answer is empty."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import read_jsonl, write_jsonl

def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();out=[]
 for r in read_jsonl(a.responses):
  if str(r.get('raw') or '').strip():continue
  trace=str(r.get('reasoning') or '').strip()
  if not trace:continue
  system=('You are a lossless formatter for a saved model reasoning trace. Extract only person or entity names that the trace itself positively identifies as direct recipients of the exact award within the stated geographic shard. Do not add names from your own knowledge. Exclude names mentioned with negation, uncertainty, rejection, as counterexamples, or outside the shard. Return strict JSON only as {"ObjectEntities":["name"]}.')
  user=f'Exact award: {r["SubjectEntity"]}\nShard: {r.get("variant","")}\nSaved truncated reasoning trace:\n---\n{trace}\n---\nFormat only positively asserted direct recipients already present in the trace.';messages=[{'role':'system','content':system},{'role':'user','content':user}]
  q={k:r.get(k) for k in ('row_index','sample_index','SubjectEntity','Relation','variant')};q.update({'request_id':str(r['request_id'])+'-trace-recovery','source_request_id':r['request_id'],'model':a.model,'temperature':0.0,'max_tokens':4096,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages});out.append(q)
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'train-only lossless JSON recovery from saved empty-final reasoning traces','source':str(a.responses),'requests':len(out),'policy':'extract only positive direct-recipient assertions already present; no new names','output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
