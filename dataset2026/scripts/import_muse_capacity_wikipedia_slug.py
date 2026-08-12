#!/usr/bin/env python3
"""Import strict integer capacity continuations from Wikipedia-slug calls."""
from __future__ import annotations
import argparse,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def main():
 ap=argparse.ArgumentParser();ap.add_argument('responses',type=Path);ap.add_argument('--subjects-from',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();vals={}
 for r in read_jsonl(a.responses):
  raw=raw_content(r).strip();m=re.fullmatch(r'(\d{2,7})',raw);vals[str(r['SubjectEntity'])]=[m.group(1)] if m else []
 rows=[{'SubjectEntity':r['SubjectEntity'],'Relation':'hasCapacity','ObjectEntities':vals.get(str(r['SubjectEntity']),[])} for r in read_jsonl(a.subjects_from) if r.get('Relation')=='hasCapacity'];a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,rows);print({'rows':len(rows),'values':sum(bool(r['ObjectEntities']) for r in rows)})
if __name__=='__main__':main()
