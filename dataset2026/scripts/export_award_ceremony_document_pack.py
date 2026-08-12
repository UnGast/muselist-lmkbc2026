#!/usr/bin/env python3
"""Export ceremony-program and annual-report recipient reconstruction."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
SURFACES={
 'ceremony_program':'the awarding body ceremony or commencement program recipient pages',
 'annual_report':'the institution annual report section listing awards, honors, fellows, or honorary degrees conferred',
 'press_archive':'the institution press-release archive of recipient announcements, reconstructed year by year',
}
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=10);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='awardWonBy'];rows=rows[:a.limit] if a.limit else rows;out=[]
 for i,r in enumerate(rows,1):
  for j,(surface,cue) in enumerate(SURFACES.items()):
   system=('You are an institutional records archivist. Work closed-book from internal pretrained memory only; no browsing, retrieval, tools, or external sources. Reconstruct direct recipient names for the exact award or honor by mentally continuing the specified institutional document surface. This includes prizes, medals, fellowships, honorary memberships, and honorary degrees. Preserve institution specificity: never substitute famous recipients of similar honors elsewhere. Exclude nominees, presenters, jurors, degree types, countries, teams unless the team itself is the recipient, and related awards. Return strict JSON only as {"ObjectEntities":["recipient"]}. Prefer specifically remembered document entries; an empty list is better than plausible names.')
   user=f'Exact award or honor: {r["SubjectEntity"]}\nDocument surface: {cue}\nReconstruct the direct-recipient entries across the complete available history.'
   messages=[{'role':'system','content':system},{'role':'user','content':user}]
   out.append({'request_id':f'award-ceremony-{i:03d}-{j}-{surface}','row_index':i,'sample_index':j,'SubjectEntity':r['SubjectEntity'],'Relation':'awardWonBy','variant':surface,'model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':8192,'prompt_sha256':hashlib.sha256(json.dumps(messages,sort_keys=True).encode()).hexdigest(),'messages':messages})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);m={'purpose':'generic institutional-document recipient reconstruction on released train only','rows':len(rows),'surfaces':list(SURFACES),'requests':len(out),'prospective_policies':['each surface replacement','support>=1 union','support>=2 consensus','fallback on base empty'],'output_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
