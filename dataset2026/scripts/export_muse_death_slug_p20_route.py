#!/usr/bin/env python3
"""Decode Wikidata P20 from an already recovered enwiki biography slug."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
MODEL='meta/muse-glimmer-30b'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--slug-pack',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=[]
 for r in read_jsonl(a.slug_pack):
  slug=str(r.get('article_slug') or '');s=str(r['SubjectEntity']);prefix=f'WIKIDATA SITELINK RESOLUTION\nenwiki_title\tproperty\tvalue_label\n{slug}\tP20\t'
  system='Continue exactly the unfinished formal Wikidata export from internal pretrained memory. P20 means place of death. Emit one canonical municipality label only, or UNKNOWN if the linked entity has no specifically remembered P20 value. Do not infer from residence, birthplace, burial, nationality, or general biography. No prose, alternatives, browsing, or tools.';m=[{'role':'system','content':system},{'role':'user','content':'Complete only the P20 value_label.'},{'role':'assistant','content':prefix}]
  out.append({'request_id':r['request_id'].replace('wikivalue','slug-p20'),'row_index':r['row_index'],'sample_index':0,'SubjectEntity':s,'Relation':'personHasCityOfDeath','variant':'slug_p20','article_slug':slug,'assistant_prefill':prefix,'model':MODEL,'temperature':0.0,'max_tokens':1024,'prompt_sha256':hashlib.sha256(json.dumps(m,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'messages':m})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'requests':len(out)},indent=2))
if __name__=='__main__':main()
