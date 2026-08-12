#!/usr/bin/env python3
"""Conservatively parse raw year/recipient wikitable continuations."""
from __future__ import annotations
import argparse,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
YEAR=re.compile(r'(?:18|19|20)\d{2}(?:[-–](?:\d{2}|\d{4}))?')
BAD=re.compile(r'unknown|uncertain|maybe|possibly|nominee|\[\[File:|\{\{|<ref|\?',re.I)
def clean(v):return re.sub(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]",r'\1',v).replace("'''",'').replace("''",'').strip(' |!')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('responses',type=Path);ap.add_argument('--subjects-from',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--sample-index',type=int);a=ap.parse_args();vals={}
 for r in read_jsonl(a.responses):
  if a.sample_index is not None and int(r.get('sample_index',0))!=a.sample_index:continue
  out=[];seen=set()
  for line in raw_content(r).splitlines():
   line=line.strip().lstrip('|!').strip()
   if '||' not in line:continue
   fields=[clean(x) for x in line.split('||')];year=next((x for x in fields if YEAR.fullmatch(x)),None)
   if not year:continue
   names=[x for x in fields if x!=year and x and not YEAR.fullmatch(x)]
   if len(names)!=1:continue
   name=names[0]
   if len(name)>160 or BAD.search(name) or name.casefold() in {'recipient','recipients','winner','winners'}:continue
   key=name.casefold()
   if key not in seen:seen.add(key);out.append(name)
  vals[str(r['SubjectEntity'])]=out
 rows=[{'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','ObjectEntities':vals.get(str(r['SubjectEntity']),[])} for r in read_jsonl(a.subjects_from) if r.get('Relation')=='awardWonBy'];a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,rows);print({'rows':len(rows),'recipients':sum(len(r['ObjectEntities']) for r in rows)})
if __name__=='__main__':main()
