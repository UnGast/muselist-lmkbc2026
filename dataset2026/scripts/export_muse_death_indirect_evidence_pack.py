#!/usr/bin/env python3
"""Export indirect, non-city-answer death-location evidence probes."""

from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import read_jsonl, write_jsonl

MODEL = "meta/muse-glimmer-30b"
PROBES = {
    "institution": "Reconstruct the exact hospital, residence, hotel, battlefield, facility, or other venue where the person died. Do not state a city unless it is inseparable from the venue's canonical name.",
    "obituary_dateline": "Reconstruct the location-bearing dateline or opening location phrase an authoritative contemporary obituary would have used for this person's death. Do not answer a normalized death city directly.",
    "final_geography": "Reconstruct the person's final-life geography: last residence, terminal event location, and nearby funeral or burial geography. Label each remembered clue; do not conclude with a death city.",
}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--limit", type=int, default=20); args=ap.parse_args()
    rows=[r for r in read_jsonl(args.input) if r.get("Relation")=="personHasCityOfDeath"]
    if args.limit: rows=rows[:args.limit]
    req=[]
    for i,row in enumerate(rows,1):
        subject=str(row["SubjectEntity"])
        for j,(variant,instruction) in enumerate(PROBES.items()):
            system=("You are a meticulous historical-biographical evidence clerk working from internal memory only. " + instruction + " No browsing, tools, invented certainty, or generic biography. If truly unknown, output UNKNOWN. Emit concise evidence only.")
            user=f"Person: {subject}\nReturn the requested indirect evidence."
            req.append({"request_id":f"death-indirect-{i:03d}-{j:02d}-{variant}","row_index":i,"sample_index":j,"SubjectEntity":subject,"Relation":"personHasCityOfDeath","variant":variant,"model":MODEL,"temperature":0.0,"max_tokens":768,"prompt_sha256":hashlib.sha256((system+'\n'+user).encode()).hexdigest(),"messages":[{"role":"system","content":system},{"role":"user","content":user}]})
    args.output.parent.mkdir(parents=True,exist_ok=True); write_jsonl(args.output,req); print(json.dumps({"subjects":len(rows),"requests":len(req),"variants":list(PROBES)},indent=2))
if __name__=="__main__": main()
