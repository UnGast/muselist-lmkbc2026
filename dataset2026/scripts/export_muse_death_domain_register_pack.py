#!/usr/bin/env python3
"""Export dynamic profession-register death-city reconstruction prompts."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from lmkbc_utils import read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=20);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get('Relation')=='personHasCityOfDeath'][:a.limit];out=[]
 for i,r in enumerate(rows,1):
  s=str(r['SubjectEntity']);system=("You are a closed-book authority-register archivist. Use internal pretrained memory only; no browsing, tools, search, retrieval, or outside facts. For the exact person, silently determine their professional domain and choose the narrowest authoritative memorial register that would maintain their death record: for example a sports federation/almanac, national academy, parliamentary archive, military register, university memorial, arts institution, professional society, or publisher/film/theatre archive. Reconstruct that register's entry rather than a generic biography. Decode only the municipality in its died/place-of-death field. Distinguish birthplace, residence, workplace, burial place, hospital name, obituary dateline, country, and region. Return strict JSON only as {\"ObjectEntities\":[\"canonical city\"]}; return an empty list if the person is living, the identity/register is uncertain, or the municipality is not specifically remembered. No explanation.");user=f"Exact person: {s}\nRelation: personHasCityOfDeath\nSelect the domain authority register silently and decode its death-city field."
  out.append({'request_id':f'death-domain-register-{i:03d}','row_index':i,'sample_index':0,'SubjectEntity':s,'Relation':'personHasCityOfDeath','variant':'dynamic_domain_register','model':'meta/muse-glimmer-30b','temperature':0.0,'max_tokens':4096,'messages':[{'role':'system','content':system},{'role':'user','content':user}]})
 a.output.parent.mkdir(parents=True,exist_ok=False);write_jsonl(a.output,out);d=hashlib.sha256(a.output.read_bytes()).hexdigest();m={'purpose':'Released-train dynamic profession-register death-city recall','subjects':len(rows),'requests':len(out),'output_sha256':d};a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
if __name__=='__main__':main()
