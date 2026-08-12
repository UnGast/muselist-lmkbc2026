#!/usr/bin/env python3
"""Cross-fit death-city priors from coarse same-model geography traces."""
from __future__ import annotations
import argparse,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,read_jsonl,write_jsonl
REL='personHasCityOfDeath'
def fold(s,n=5):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'big')%n
def parse(raw):
 try:d=json.loads(raw)
 except Exception:
  m=re.search(r'\{.*\}',raw,re.S)
  try:d=json.loads(m.group(0)) if m else {}
  except:d={}
 return {k:str(d.get(k) or 'unknown').strip().casefold() for k in ('country','region')}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gold',type=Path,required=True);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--lattice',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True);a=ap.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
 base=[r for r in read_jsonl(a.base) if r.get('Relation')==REL];subjects=[r['SubjectEntity'] for r in base];keys=set(subjects);bm={r['SubjectEntity']:[str(v) for v in canonical_objects(r)] for r in base};gold=[r for r in read_jsonl(a.gold) if r.get('Relation')==REL and r['SubjectEntity'] in keys];gm={r['SubjectEntity']:[str(v) for v in canonical_objects(r)] for r in gold};geo={}
 for r in read_jsonl(a.lattice):
  if r.get('variant')=='country_region':geo[r['SubjectEntity']]=parse(raw_content(r))
 results=[]
 schemes={'country':('country',),'country_region':('country','region'),'region':('region',)}
 for name,fields in schemes.items():
  for topn in (1,2,3,5):
   alt=[]
   for s in subjects:
    fit=[x for x in subjects if fold(x)!=fold(s)];group=[x for x in fit if all(geo.get(x,{}).get(f)==geo.get(s,{}).get(f) and geo.get(s,{}).get(f)!='unknown' for f in fields)];counts=Counter(v for x in group for v in gm.get(x,[]));vals=[v for v,_ in counts.most_common(topn)]
    alt.append({'SubjectEntity':s,'Relation':REL,'ObjectEntities':vals})
   amap={r['SubjectEntity']:r['ObjectEntities'] for r in alt};policies={'alternate':alt,'fallback_empty':[],'union':[]}
   for s in subjects:
    bv=bm.get(s,[]);av=amap[s];policies['fallback_empty'].append({'SubjectEntity':s,'Relation':REL,'ObjectEntities':bv or av});policies['union'].append({'SubjectEntity':s,'Relation':REL,'ObjectEntities':list(dict.fromkeys(bv+av))})
   for mode,rows in policies.items():
    score=evaluate_matching_predictions(rows,gold)[REL];results.append({'scheme':name,'fields':fields,'topn':topn,'mode':mode,'f1':score['macro-f1'],'precision':score['macro-p'],'recall':score['macro-r'],'rows':rows})
 results.sort(key=lambda r:(-r['f1'],-r['precision'],r['scheme'],r['topn'],r['mode']));best=results[0];op=a.output_dir/'best.oof.predictions.jsonl';write_jsonl(op,best.pop('rows'));summary=[]
 for r in results:r.pop('rows',None);summary.append(r)
 report={'subjects':len(subjects),'geography_coverage':sum(s in geo for s in subjects),'best':{**best,'predictions':str(op)},'results':summary};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'best':report['best'],'top20':summary[:20]},indent=2))
if __name__=='__main__':main()
