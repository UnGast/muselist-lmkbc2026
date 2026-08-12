#!/usr/bin/env python3
"""Resolve an enwiki article slug before continuing its capacity field."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
MODEL="meta/muse-glimmer-30b"
def h(m):return hashlib.sha256(json.dumps(m,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def slug(raw):
 try:v=str(json.loads(raw).get("article_slug") or "").strip()
 except Exception:return ""
 return v if re.fullmatch(r"[A-Za-z0-9_()%.,'\-]+",v) and not re.search(r"unknown|placeholder|\.\.\.",v,re.I) else ""
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path);ap.add_argument('--slug-responses',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--limit',type=int,default=20);a=ap.parse_args();out=[]
 if a.input:
  rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='hasCapacity'][:a.limit or None]
  for i,r in enumerate(rows,1):
   s=str(r['SubjectEntity']);system='Resolve the exact English Wikipedia article identity for this venue from internal memory only, without mentioning or estimating its capacity. Return JSON only: {"article_slug":string|null}. Use the exact title slug after /wiki/ with underscores. If no exact dedicated article is specifically remembered, use null. No browsing, tools, guessed disambiguators, placeholders, or prose.';m=[{'role':'system','content':system},{'role':'user','content':f'Exact venue: {s}'}]
   out.append({'request_id':f'capacity-wikislug-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'hasCapacity','variant':'wikipedia_slug','model':MODEL,'temperature':0.0,'max_tokens':512,'prompt_sha256':h(m),'messages':m})
 elif a.slug_responses:
  for r in read_jsonl(a.slug_responses):
   v=slug(raw_content(r));s=str(r['SubjectEntity'])
   if not v:continue
   prefix=f'SOURCE: https://en.wikipedia.org/wiki/{v}\n{{{{Infobox venue\n| name = {s}\n| capacity = '
   system='Continue exactly the unfinished raw-wikitext infobox field from internal pretrained memory of the identified article. Emit one base-10 integer only, or UNKNOWN if that exact article/field is not specifically remembered. No commas, prose, ranges, estimates, alternate eras, browsing, or tools.';m=[{'role':'system','content':system},{'role':'user','content':'Complete only the capacity field.'},{'role':'assistant','content':prefix}]
   out.append({'request_id':r['request_id'].replace('wikislug','wikivalue'),'row_index':r['row_index'],'sample_index':0,'SubjectEntity':s,'Relation':'hasCapacity','variant':'wikipedia_slug_capacity','article_slug':v,'assistant_prefill':prefix,'model':MODEL,'temperature':0.0,'max_tokens':256,'prompt_sha256':h(m),'messages':m})
 else:raise SystemExit('provide --input or --slug-responses')
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'requests':len(out)},indent=2))
if __name__=='__main__':main()
