#!/usr/bin/env python3
"""Turn saved indirect death evidence into same-model city adjudication prompts."""

from __future__ import annotations

import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl, write_jsonl

MODEL="meta/muse-glimmer-30b"
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--responses",type=Path,required=True); ap.add_argument("--output",type=Path,required=True); args=ap.parse_args()
    grouped=defaultdict(dict); indices={}
    for r in read_jsonl(args.responses): grouped[str(r["SubjectEntity"])][str(r["variant"])]=raw_content(r); indices[str(r["SubjectEntity"])]=int(r["row_index"])
    req=[]
    for subject in sorted(grouped,key=indices.get):
        evidence='\n'.join(f"[{k}] {v or 'UNKNOWN'}" for k,v in sorted(grouped[subject].items()))
        system=("You are a conservative geographic adjudicator. Resolve the municipality where the person died using only the supplied closed-book traces. Distinguish death place from residence, burial, hospital namesake, and obituary publication dateline. Emit JSON {\"city\":\"canonical city name\"} only when the traces support one coherent municipality; otherwise emit {\"city\":null}. No browsing or extra facts.")
        user=f"Person: {subject}\nIndirect traces:\n{evidence}"
        req.append({"request_id":f"death-indirect-judge-{indices[subject]:03d}","row_index":indices[subject],"sample_index":0,"SubjectEntity":subject,"Relation":"personHasCityOfDeath","variant":"indirect_adjudicator","model":MODEL,"temperature":0.0,"max_tokens":768,"prompt_sha256":hashlib.sha256((system+'\n'+user).encode()).hexdigest(),"messages":[{"role":"system","content":system},{"role":"user","content":user}]})
    args.output.parent.mkdir(parents=True,exist_ok=True); write_jsonl(args.output,req); print(json.dumps({"subjects":len(req),"requests":len(req)},indent=2))
if __name__=="__main__": main()
