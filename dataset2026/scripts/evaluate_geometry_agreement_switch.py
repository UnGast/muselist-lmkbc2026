#!/usr/bin/env python3
"""Train-gate fixed active/geometry switches using only three-view agreement."""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import evaluate_matching_predictions,normalize_string,parse_numeric_candidates,parse_object_list,read_jsonl,write_jsonl
def val(r):
 x=parse_object_list(raw_content(r)) or parse_numeric_candidates(raw_content(r));return str(x[0]) if x else ''
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--responses',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);base={r['SubjectEntity']:r for r in read_jsonl(a.base) if r.get('Relation')=='hasArea'};views=defaultdict(list)
 for r in read_jsonl(a.responses):views[r['SubjectEntity']].append(val(r))
 policies={f'switch_support{n}':[] for n in (2,3)};audit=[]
 for subject,row in base.items():
  b=[str(x) for x in row.get('ObjectEntities',[])];vs=[x for x in views[subject] if x];count=Counter(normalize_string(x) for x in vs);winner,support=count.most_common(1)[0] if count else ('',0);surface=next((x for x in vs if normalize_string(x)==winner),'');audit.append({'SubjectEntity':subject,'base':b,'views':vs,'winner':surface,'support':support,'disagrees':bool(surface and (not b or normalize_string(b[0])!=winner))})
  for n in (2,3):policies[f'switch_support{n}'].append({'SubjectEntity':subject,'Relation':'hasArea','ObjectEntities':[surface] if support>=n else b})
 report={'base':evaluate_matching_predictions(list(base.values()),read_jsonl(a.gold))['hasArea'],'policies':{}}
 write_jsonl(a.output_dir/'audit.jsonl',audit)
 for name,rows in policies.items():
  path=a.output_dir/f'{name}.predictions.jsonl';write_jsonl(path,rows);report['policies'][name]={'score':evaluate_matching_predictions(rows,read_jsonl(a.gold))['hasArea'],'changes':sum(x['disagrees'] and x['support']>=int(name[-1]) for x in audit),'predictions':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 (a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
