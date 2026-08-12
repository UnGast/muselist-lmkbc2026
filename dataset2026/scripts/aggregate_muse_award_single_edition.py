#!/usr/bin/env python3
"""Parse and union one-edition award responses by subject."""
from __future__ import annotations
import argparse,json,re
from pathlib import Path
from lmkbc_utils import normalize_string,read_jsonl,write_jsonl,evaluate_predictions
def raw(r):
 for k in ('raw','content','response','raw_response','text','output'):
  if isinstance(r.get(k),str):return r[k]
 x=r.get('choices')
 if isinstance(x,list) and x:
  m=x[0].get('message',{});return m.get('content','') if isinstance(m,dict) else ''
 return ''
def reasoning_vals(r):
 text=r.get('reasoning','')
 if not isinstance(text,str):return []
 year=str(r.get('edition_year',''))
 banned=('?',' maybe',' might',' could',' not sure',' wait',' actually',' recall',' think',' alternative',' probably',' possibly',' check')
 candidates=[]
 for line in text.splitlines():
  line=line.strip(); low=' '+line.casefold()
  if not line or ':' not in line or year not in line or any(x in low for x in banned):continue
  # Accept only concise register-like lines, not instructions or narrative.
  if len(line)>260 or not (line.startswith(year) or re.match(rf'^.{0,80}\b{year}\b[^:]*:',line)):continue
  tail=line.split(':',1)[1].strip().rstrip('.')
  tail=re.split(r'\s+for\s+',tail,maxsplit=1,flags=re.I)[0]
  if not tail or len(tail)>180:continue
  parts=re.split(r'\s*(?:,|\band\b|;)\s*',tail,flags=re.I)
  vals=[]
  for v in parts:
   v=re.sub(r'\s*\([^)]*\)\s*',' ',v).strip(' .-')
   if v and 1<=len(v.split())<=8 and not any(ch in v for ch in '{}[]'):vals.append(v)
  if vals:candidates=vals
 return candidates
def vals(text):
 # Prefer the last valid JSON object, allowing reasoning before it.
 dec=json.JSONDecoder(); found=[]
 for i,c in enumerate(text):
  if c!='{':continue
  try:o,_=dec.raw_decode(text[i:])
  except Exception:continue
  if isinstance(o,dict) and isinstance(o.get('ObjectEntities'),list):found=o['ObjectEntities']
 out=[];seen=set()
 for v in found:
  if not isinstance(v,str):continue
  v=v.strip();n=normalize_string(v)
  if n and n not in seen:seen.add(n);out.append(v)
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--responses',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gold',type=Path);a=p.parse_args();group={};bad=0
 for r in read_jsonl(a.responses):
  k=(r['SubjectEntity'],r['Relation']);group.setdefault(k,[]);v=vals(raw(r));
  if v==['recipient'] or not v:v=reasoning_vals(r)
  bad+=not bool(raw(r))
  seen={normalize_string(x) for x in group[k]}
  for x in v:
   if normalize_string(x) not in seen:group[k].append(x);seen.add(normalize_string(x))
 out=[{'SubjectEntity':k[0],'Relation':k[1],'ObjectEntities':v} for k,v in group.items()];write_jsonl(a.output,out);rep={'responses':str(a.responses),'rows':len(out),'empty_raw':bad,'output':str(a.output)}
 if a.gold:rep['score']=evaluate_predictions(out,read_jsonl(a.gold))['awardWonBy']
 a.output.with_suffix('.report.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
