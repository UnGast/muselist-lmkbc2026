#!/usr/bin/env python3
"""Export capacity recall prompts from saved same-model registry identities."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def record(text):
 try:return json.loads(text)
 except Exception:
  try:return json.loads(text[text.find('{'):text.rfind('}')+1])
  except Exception:return {}
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=[]
 for r in read_jsonl(a.responses):
  identity=record(raw_content(r));s=str(r['SubjectEntity']);system=("You are decoding one exact numeric field from a tentative venue registry identity produced independently by the same model. Verify the identity silently. Use internal memory only; no browsing, tools, retrieval, analogical estimation, or generic round-number guessing. Return JSON only as {\"ObjectEntities\":[\"integer\"]}; return an empty list unless you specifically remember the standard maximum spectator/event capacity for that exact canonical or historical venue identity. Do not return attendance, temporary layout unless the entity itself is temporary, dimensions, year, cost, population, ranges, commas, or units.");user=f"Original venue label: {s}\nTentative non-numeric registry record: {json.dumps(identity,ensure_ascii=False,sort_keys=True)}\nDecode the hasCapacity field."
  out.append({'request_id':r['request_id'].replace('registry','registry-answer'),'row_index':r['row_index'],'sample_index':0,'SubjectEntity':s,'Relation':'hasCapacity','variant':'capacity_from_registry','identity_record':identity,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train capacity decode from same-model venue registry identity','requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
