#!/usr/bin/env python3
"""Export capacity reconstruction via latent component decomposition and summation."""

from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import read_jsonl, write_jsonl

ROUTES = {
    "seating_bowl": "Reconstruct the remembered seating-bowl inventory: named stands, tiers, ends, terraces, boxes, and other spectator zones.",
    "ticket_manifest": "Reconstruct a sold-event ticket inventory: allocations by stand/level/zone plus non-sale seats, then the configured total.",
    "occupancy_schedule": "Reconstruct the venue's architectural or fire-code occupancy schedule by spectator section and the published total.",
}

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--input",type=Path,required=True); p.add_argument("--output",type=Path,required=True); p.add_argument("--limit",type=int,default=20); p.add_argument("--model",default="meta/muse-glimmer-30b"); a=p.parse_args()
    rows=[r for r in read_jsonl(a.input) if r.get("Relation")=="hasCapacity"]
    if a.limit: rows=rows[:a.limit]
    out=[]
    for i,row in enumerate(rows,1):
        subject=str(row["SubjectEntity"])
        for j,(route,instruction) in enumerate(ROUTES.items()):
            system=("Use internal memory only; no browsing, tools, search, or external facts. Act as a venue operations analyst. "
                    "Do not jump directly to a familiar rounded number. First recover independently remembered component counts, "
                    "then add them arithmetically. If components are incomplete, still provide one best reconstructed total. "
                    "Return JSON only as {\"components\":[{\"zone\":string,\"count\":integer}],\"computed_total\":integer,\"published_total\":integer}.")
            user=f"Exact venue: {subject}\nRelation: hasCapacity\n{instruction} The target is the official spectator capacity, not attendance, area, or a temporary concert configuration."
            out.append({"request_id":f"capacity-decompose-{i:03d}-{j:02d}-{route}","row_index":i,"sample_index":j,"SubjectEntity":subject,"Relation":"hasCapacity","route":route,"model":a.model,"temperature":0.0,"max_tokens":2048,"prompt_sha256":hashlib.sha256((system+'\n'+user).encode()).hexdigest(),"messages":[{"role":"system","content":system},{"role":"user","content":user}]})
    a.output.parent.mkdir(parents=True,exist_ok=True); write_jsonl(a.output,out)
    m={"purpose":"Released-train capacity component-decomposition gate","input":str(a.input),"output":str(a.output),"sha256":hashlib.sha256(a.output.read_bytes()).hexdigest(),"subjects":len(rows),"requests":len(out),"routes":list(ROUTES),"model":a.model}
    a.output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n'); print(json.dumps(m,indent=2))

if __name__=="__main__": main()
