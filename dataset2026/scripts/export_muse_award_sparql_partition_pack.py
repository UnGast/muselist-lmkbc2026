#!/usr/bin/env python3
"""Complete canonical recipientLabel CSV cells from partitioned SPARQL surfaces."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lmkbc_utils import read_jsonl,write_jsonl

MODEL="meta/muse-glimmer-30b";PARTS=("A-E","F-J","K-O","P-T","U-Z")


def main():
 p=argparse.ArgumentParser();p.add_argument("--input",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--limit",type=int,default=10);a=p.parse_args();rows=[r for r in read_jsonl(a.input) if r.get("Relation")=="awardWonBy"][:a.limit or None];out=[]
 for i,r in enumerate(rows,1):
  award=str(r["SubjectEntity"])
  for j,part in enumerate(PARTS):
   prefix=("WIKIDATA QUERY SERVICE CSV EXPORT\n"
           "SELECT DISTINCT ?recipientLabel WHERE { ?recipient wdt:P166 ?award . "
           f'?award rdfs:label "{award}"@en . SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }} }}\n'
           f"FILTER: canonical English recipientLabel sorts by first character in {part}\nrecipientLabel\n")
   system=("Continue the unfinished cached Wikidata Query Service CSV result from internal pretrained memory. Emit only "
           "exact canonical English `recipientLabel` result cells for direct recipients of the exact award whose label "
           f"sorts in {part}, one CSV cell per line. Preserve accents, initials, middle names, suffixes, and transliteration "
           "exactly as the knowledge-base label. Exclude aliases, nominees, related awards, years, prose, headers, guessed "
           "people, browsing, and tools. If no exact result cells are specifically remembered, emit nothing.")
   m=[{"role":"system","content":system},{"role":"user","content":f"Continue only the {part} result cells."},{"role":"assistant","content":prefix}]
   out.append({"request_id":f"award-sparql-part-{i:03d}-{j:02d}","row_index":i,"sample_index":j,"SubjectEntity":award,"Relation":"awardWonBy","variant":part,"assistant_prefill":prefix,"model":MODEL,"temperature":0.0,"max_tokens":8192,"messages":m,"prompt_sha256":hashlib.sha256(json.dumps(m,sort_keys=True,ensure_ascii=False).encode()).hexdigest()})
 a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({"subjects":len(rows),"requests":len(out),"partitions":list(PARTS)},indent=2))


if __name__=="__main__":main()
