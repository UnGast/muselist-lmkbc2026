#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,read_jsonl,write_jsonl
LABEL=re.compile(r"^\s*([^\n\t]{1,120})\s*$")
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--base',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True);base_rows=[r for r in read_jsonl(a.base) if r.get('Relation')=='personHasCityOfDeath'];base={r['SubjectEntity']:canonical_objects(r) for r in base_rows};alt={};audit=[]
 for r in read_jsonl(a.responses):
  raw=raw_content(r);m=LABEL.fullmatch(raw);v=m.group(1).strip() if m else ''
  if re.search(r'unknown|municipality|Q\d|http|place of death',v,re.I):v=''
  alt[r['SubjectEntity']]=[v] if v else [];audit.append({'SubjectEntity':r['SubjectEntity'],'qid':r.get('qid'),'raw':raw,'label':v})
 policies={}
 for name in ('replace_nonempty','fallback_empty'):
  rows=[]
  for r in base_rows:
   s=r['SubjectEntity'];v=base[s];x=alt.get(s,[])
   if name=='replace_nonempty' and x:v=x
   if name=='fallback_empty' and not v and x:v=x
   rows.append({'SubjectEntity':s,'Relation':'personHasCityOfDeath','ObjectEntities':v})
  path=a.output_dir/f'{name}.predictions.jsonl';write_jsonl(path,rows);policies[name]={'score':evaluate_matching_predictions(rows,list(read_jsonl(a.gold)))['personHasCityOfDeath'],'changes':sum(set(canonical_objects(r))!=set(base[r['SubjectEntity']]) for r in rows),'predictions':str(path)}
 report={'base':evaluate_matching_predictions(base_rows,list(read_jsonl(a.gold)))['personHasCityOfDeath'],'labels':sum(bool(v) for v in alt.values()),'policies':policies};write_jsonl(a.output_dir/'audit.jsonl',audit);(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
