#!/usr/bin/env python3
"""Resolve an enwiki recipient-list article before continuing its raw wikitable."""
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
MODEL='meta/muse-glimmer-30b'
def slug(raw):
 try:v=str(json.loads(raw).get('list_article_slug') or '').strip()
 except:return ''
 return v if re.fullmatch(r"[A-Za-z0-9_()%.,'\-]+",v) and not re.search(r'unknown|placeholder|example|\.\.\.',v,re.I) else ''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path);ap.add_argument('--slug-responses',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--limit',type=int,default=10);ap.add_argument('--samples',type=int,default=1);ap.add_argument('--temperature',type=float,default=0.0);ap.add_argument('--reverse',action='store_true');ap.add_argument('--scored-original',action='store_true',help='Reproduce the exact scored-original validation ledger prompt.');a=ap.parse_args();out=[]
 if a.input:
  rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'][:a.limit or None]
  for i,r in enumerate(rows,1):
   s=str(r['SubjectEntity']);system='Resolve the exact English Wikipedia article whose primary content is the chronological list, table, or roll of direct recipients of this exact award. Work from internal memory only and do not name recipients. Return JSON only: {"list_article_slug":string|null,"table_section":string|null}. Use the exact title slug after /wiki/ with underscores. Do not return the general award article unless its primary page itself contains the recipient table. If no exact list surface is specifically remembered, use null. No browsing, tools, guessed titles, placeholders, or prose.';m=[{'role':'system','content':system},{'role':'user','content':f'Exact award: {s}'}]
   out.append({'request_id':f'award-wikilist-slug-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'awardWonBy','variant':'wikipedia_list_slug','model':MODEL,'temperature':0.0,'max_tokens':768,'prompt_sha256':hashlib.sha256(json.dumps(m,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'messages':m})
 elif a.slug_responses:
  for r in read_jsonl(a.slug_responses):
   v=slug(raw_content(r));s=str(r['SubjectEntity'])
   if not v:continue
   if a.scored_original:
    if a.reverse: raise SystemExit('--scored-original cannot be combined with --reverse')
    prefix=f'SOURCE: https://en.wikipedia.org/wiki/{v}\nRAW WIKITABLE EXPORT FOR EXACT AWARD: {s}\n|-\n| year || recipient\n|-\n| '
    system='Continue the unfinished raw-wikitable recipient roll from internal pretrained memory of the identified list article. Emit chronological rows only as `year || direct recipient`, one recipient per row. Continue as many specifically remembered rows as possible. Exclude nominees, teams unless directly awarded, related awards, prose, headings, guesses, browsing, and tools.'
   else:
    direction='REVERSE CHRONOLOGICAL (NEWEST TO OLDEST)' if a.reverse else 'CHRONOLOGICAL (OLDEST TO NEWEST)';prefix=f'SOURCE: https://en.wikipedia.org/wiki/{v}\nRAW WIKITABLE EXPORT FOR EXACT AWARD: {s}\nORDER: {direction}\n|-\n| year || recipient\n|-\n| '
    system=('Continue the unfinished raw-wikitable recipient roll from internal pretrained memory of the identified list article. '
            + ('Begin with the newest specifically remembered edition and work backward. ' if a.reverse else 'Begin with the oldest specifically remembered edition and work forward. ')
            + 'Emit rows only as `year || direct recipient`, one recipient per row. Continue as many specifically remembered rows as possible. Exclude nominees, teams unless directly awarded, related awards, prose, headings, guesses, browsing, and tools.')
   m=[{'role':'system','content':system},{'role':'user','content':'Continue only table rows.'},{'role':'assistant','content':prefix}]
   for sample in range(a.samples):
    tag='reverse' if a.reverse else 'forward';request_tag=f'ledger-s{sample+1}' if a.scored_original else f'ledger-{tag}-s{sample+1}';out.append({'request_id':r['request_id'].replace('slug',request_tag),'row_index':r['row_index'],'sample_index':sample,'SubjectEntity':s,'Relation':'awardWonBy','variant':'wikipedia_list_ledger' if a.scored_original else f'wikipedia_list_ledger_{tag}','list_article_slug':v,'assistant_prefill':prefix,'model':MODEL,'temperature':a.temperature,'max_tokens':8192,'prompt_sha256':hashlib.sha256(json.dumps(m,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'messages':m})
 else:raise SystemExit('provide --input or --slug-responses')
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'requests':len(out)},indent=2))
if __name__=='__main__':main()
