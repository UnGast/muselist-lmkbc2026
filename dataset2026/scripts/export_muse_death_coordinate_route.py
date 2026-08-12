#!/usr/bin/env python3
"""Two-stage closed-book death-place recall through geographic coordinates."""
from __future__ import annotations

import argparse, hashlib, json, re
from pathlib import Path

from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

COORD = re.compile(r'^\s*\{"lat":\s*(-?\d{1,2}(?:\.\d+)?),\s*"lon":\s*(-?\d{1,3}(?:\.\d+)?)\}\s*$')


def main() -> None:
 p=argparse.ArgumentParser();p.add_argument('--subjects-from',type=Path);p.add_argument('--coordinates-from',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);p.add_argument('--model',default='meta/muse-glimmer-30b');a=p.parse_args();out=[]
 if a.coordinates_from:
  for i,r in enumerate(read_jsonl(a.coordinates_from),1):
   raw=raw_content(r);m=COORD.fullmatch(raw)
   if not m:continue
   lat,lon=map(float,m.groups())
   if not (-90<=lat<=90 and -180<=lon<=180):continue
   s=r['SubjectEntity'];system='You are a closed-book reverse geocoder. Resolve the supplied latitude/longitude to the canonical English municipality label containing that point. Emit JSON only: {"city":"name"} or {"city":null}. Do not use browsing or tools. Do not return a country, region, district, hospital, cemetery, or coordinates.';user=f'Person identity (disambiguation only): {s}\nDeath-event coordinate: {lat:.4f}, {lon:.4f}\nReturn the containing city, town, or municipality.';msgs=[{'role':'system','content':system},{'role':'user','content':user}]
   out.append({'request_id':f'death-coordinate-city-{i:03d}','row_index':r['row_index'],'sample_index':0,'SubjectEntity':s,'Relation':'personHasCityOfDeath','lat':lat,'lon':lon,'model':a.model,'temperature':0.0,'max_tokens':1024,'prompt_sha256':hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest(),'messages':msgs})
 else:
  rows=[r for r in read_jsonl(a.subjects_from) if r.get('Relation')=='personHasCityOfDeath'][:a.limit]
  for i,r in enumerate(rows,1):
   s=r['SubjectEntity'];system='You reconstruct damaged biographical authority records using internal pretrained memory only. Recall the approximate latitude and longitude of the location where this exact person died, without naming any place. Do not browse, use tools, or derive it from nationality, birthplace, residence, career, burial, or hospital affiliation. If the death event or its location is not specifically remembered, return nulls. Emit JSON only: {"lat":number|null,"lon":number|null}.';user=f'Exact person: {s}\nRecover only the death-event coordinate. Never state a city or country.';msgs=[{'role':'system','content':system},{'role':'user','content':user}]
   out.append({'request_id':f'death-coordinate-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'personHasCityOfDeath','model':a.model,'temperature':0.0,'max_tokens':1536,'prompt_sha256':hashlib.sha256(json.dumps(msgs,sort_keys=True).encode()).hexdigest(),'messages':msgs})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);a.output.with_suffix('.manifest.json').write_text(json.dumps({'requests':len(out),'stage':'city' if a.coordinates_from else 'coordinate','model':a.model},indent=2)+'\n');print({'requests':len(out)})
if __name__=='__main__':main()
