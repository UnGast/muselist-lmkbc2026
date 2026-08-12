#!/usr/bin/env python3
"""Import strict city continuations from biography-slug death_place calls."""
from __future__ import annotations
import argparse,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
BAD=re.compile(r"unknown|uncertain|maybe|possibly| or |/|\[|\{|\||\n",re.I)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('responses',type=Path);ap.add_argument('--subjects-from',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();vals={}
 for r in read_jsonl(a.responses):
  v=raw_content(r).strip().strip('"\'').strip()
  if v and len(v)<=100 and not BAD.search(v) and not re.fullmatch(r"\d+",v):vals[str(r['SubjectEntity'])]=[v]
 rows=[{'SubjectEntity':r['SubjectEntity'],'Relation':'personHasCityOfDeath','ObjectEntities':vals.get(str(r['SubjectEntity']),[])} for r in read_jsonl(a.subjects_from) if r.get('Relation')=='personHasCityOfDeath']
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,rows);print({'rows':len(rows),'cities':sum(bool(r['ObjectEntities']) for r in rows)})
if __name__=='__main__':main()
