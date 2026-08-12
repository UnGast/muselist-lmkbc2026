#!/usr/bin/env python3
"""Export native-unit area memory probes."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
UNITS={'sqmi':'square miles','hectare':'hectares','acre':'acres'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasArea'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  s=str(r['SubjectEntity'])
  for j,(key,unit) in enumerate(UNITS.items()):
   system=(f"Recover a published geographic area value in {unit} from closed-book internal memory only. Do not convert from a remembered km² answer and do not estimate from scale, map dimensions, or related regions. Seek a source-native value that was actually published in {unit}, preserving its remembered precision. No browsing, tools, retrieval, or outside facts. Return strict JSON only as {{\"value\":\"number\",\"unit\":\"{key}\"}} or {{\"value\":null,\"unit\":\"{key}\"}}. No commas, ranges, units in value, or explanation.")
   user=f"Exact geographic entity: {s}\nRecover its total surface area only if specifically remembered in {unit}."
   out.append({'request_id':f'area-native-{i:03d}-{key}','row_index':i,'sample_index':j,'SubjectEntity':s,'Relation':'hasArea','unit':key,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':2048,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train source-native area-unit recall','subjects':len(rows),'units':UNITS,'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
