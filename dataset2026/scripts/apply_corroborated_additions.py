#!/usr/bin/env python3
"""Add alternate candidates only when independently present in two sources."""
from __future__ import annotations
import argparse, hashlib, json
from copy import deepcopy
from pathlib import Path
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,normalize_string,read_jsonl,write_jsonl
def key(r):return r['SubjectEntity'],r['Relation']
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--source-a',type=Path,required=True);p.add_argument('--source-b',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--relation',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);base=read_jsonl(a.base);sa={key(r):canonical_objects(r) for r in read_jsonl(a.source_a)};sb={key(r):canonical_objects(r) for r in read_jsonl(a.source_b)};out=deepcopy(base);adds=[]
 for r in out:
  if r.get('Relation')!=a.relation:continue
  k=key(r);bn={normalize_string(v) for v in canonical_objects(r)};bm={normalize_string(v):v for v in sa.get(k,[])};common={normalize_string(v) for v in sb.get(k,[])};new=[v for n,v in bm.items() if n in common and n not in bn]
  if new:r['ObjectEntities']=canonical_objects(r)+new;adds.append({'SubjectEntity':r['SubjectEntity'],'additions':new})
 op=a.output_dir/'predictions.jsonl';write_jsonl(op,out);report={'policy':'base plus normalized intersection of source A and source B additions','changed_rows':len(adds),'additions':adds,'score':evaluate_matching_predictions(out,read_jsonl(a.gold))[a.relation],'predictions':str(op),'predictions_sha256':hashlib.sha256(op.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
