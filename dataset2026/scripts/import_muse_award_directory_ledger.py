#!/usr/bin/env python3
"""Conservatively import recipient-first TSV award directory continuations."""
from __future__ import annotations
import argparse,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
BAD=re.compile(r"\b(?:no|unknown|maybe|possibly|uncertain|placeholder)\b|\.\.\.|\?",re.I)
YEAR=re.compile(r"(?:18|19|20)\d{2}(?:[-–](?:\d{2}|\d{4}))?")
def main():
 ap=argparse.ArgumentParser();ap.add_argument('responses',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--subjects-from',type=Path);a=ap.parse_args();by_subject={};seen_by_subject={}
 for r in read_jsonl(a.responses):
  subject=r['SubjectEntity'];vals=by_subject.setdefault(subject,[]);seen=seen_by_subject.setdefault(subject,set())
  for line in raw_content(r).splitlines():
   fields=[x.strip() for x in line.split('\t')]
   if len(fields)<2:continue
   name,year=fields[0],fields[-1]
   if not YEAR.fullmatch(year) or not name or BAD.search(name) or name.casefold() in {'recipient','year'}:continue
   if re.fullmatch(r'\d+',name) or len(name)>160:continue
   key=name.casefold()
   if key not in seen:seen.add(key);vals.append(name)
 out=[{'SubjectEntity':subject,'Relation':'awardWonBy','ObjectEntities':vals} for subject,vals in by_subject.items()]
 if a.subjects_from:
  rows_by_subject={r['SubjectEntity']:r for r in out}
  out=[rows_by_subject.get(r['SubjectEntity'],{'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','ObjectEntities':[]})
       for r in read_jsonl(a.subjects_from) if r.get('Relation')=='awardWonBy']
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'rows':len(out),'recipients':sum(len(r['ObjectEntities']) for r in out)},indent=2))
if __name__=='__main__':main()
