#!/usr/bin/env python3
"""Recover an award's official recipient-directory path, then continue its ledger."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
MODEL="meta/muse-glimmer-30b"
def h(m):return hashlib.sha256(json.dumps(m,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def path_from(raw):
 try:d=json.loads(raw);v=str(d.get('directory_url') or '').strip()
 except Exception:v=''
 if re.fullmatch(r'https?://[^\s"<>]+',v) and not re.search(r'(example\.com|placeholder|\.\.\.)',v,re.I):return v
 return ''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path);ap.add_argument('--path-responses',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--limit',type=int,default=10);a=ap.parse_args();out=[]
 if a.input:
  rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'][:a.limit or None]
  for i,r in enumerate(rows,1):
   s=str(r['SubjectEntity']);sys='Resolve the exact award and its awarding body from internal memory only, without naming any recipient. Return JSON only: {"awarding_body":string|null,"directory_url":"https://official-domain/path"|null,"directory_title":string|null}. The URL must be the concrete official recipient/winner/laureate archive path you specifically remember, not a guessed URL, search URL, homepage, example, or placeholder. No browsing or tools.';m=[{'role':'system','content':sys},{'role':'user','content':f'Exact award: {s}'}]
   out.append({'request_id':f'award-directory-path-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'awardWonBy','variant':'directory_path','model':MODEL,'temperature':0.0,'max_tokens':512,'prompt_sha256':h(m),'messages':m})
 elif a.path_responses:
  for r in read_jsonl(a.path_responses):
   s=str(r['SubjectEntity']);url=path_from(raw_content(r))
   if not url:continue
   prefix=f'OFFICIAL AWARD DIRECTORY EXPORT\nURL: {url}\nExact award: {s}\nrecipient\tyear\n'
   sys='Continue the assistant\'s unfinished official award-directory export from internal memory only. Treat the supplied URL as a tentative same-model memory key and verify it internally. Emit one direct recipient and optional award year per tab-separated row. Continue as many specifically remembered rows as possible. No browsing, tools, prose, nominees, judges, presenters, related awards, placeholders, or URL text.';m=[{'role':'system','content':sys},{'role':'user','content':f'Continue the direct-recipient directory for exact award: {s}'},{'role':'assistant','content':prefix}]
   out.append({'request_id':r['request_id'].replace('path','ledger'),'row_index':r['row_index'],'sample_index':0,'SubjectEntity':s,'Relation':'awardWonBy','variant':'directory_path_ledger','directory_url':url,'assistant_prefill':prefix,'model':MODEL,'temperature':0.0,'max_tokens':8192,'prompt_sha256':h(m),'messages':m})
 else:raise SystemExit('provide --input or --path-responses')
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'requests':len(out)},indent=2))
if __name__=='__main__':main()
