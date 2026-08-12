#!/usr/bin/env python3
"""Export disjoint year-range tables from recovered Wikipedia award-list slugs."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
MODEL='meta/muse-glimmer-30b';RANGES=((1900,1949),(1950,1999),(2000,2026))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--slug-pack',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=[]
 for r in read_jsonl(a.slug_pack):
  s=str(r['SubjectEntity']);slug=str(r.get('list_article_slug') or '')
  for sample,(lo,hi) in enumerate(RANGES):
   prefix=f'SOURCE: https://en.wikipedia.org/wiki/{slug}\nEXACT AWARD: {s}\nYEAR RANGE: {lo}-{hi}\nRAW WIKITABLE\n|-\n| year || recipient\n|-\n| '
   system=f'Continue the unfinished raw-wikitable export from internal pretrained memory of the identified list article. Emit every specifically remembered direct recipient whose award year is {lo} through {hi} inclusive, ordered by year, strictly as `year || direct recipient`, one recipient per row. Do not emit years outside the range, nominees, related awards, prose, headings, guesses, browsing, or tools.';m=[{'role':'system','content':system},{'role':'user','content':'Continue only in-range table rows.'},{'role':'assistant','content':prefix}]
   out.append({'request_id':f'award-wikirange-{int(r["row_index"]):03d}-{lo}-{hi}','row_index':r['row_index'],'sample_index':sample,'SubjectEntity':s,'Relation':'awardWonBy','variant':f'wikipedia_range_{lo}_{hi}','year_start':lo,'year_end':hi,'list_article_slug':slug,'assistant_prefill':prefix,'model':MODEL,'temperature':0.0,'max_tokens':8192,'prompt_sha256':hashlib.sha256(json.dumps(m,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'messages':m})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'requests':len(out)},indent=2))
if __name__=='__main__':main()
