#!/usr/bin/env python3
"""Parse published and arithmetically computed totals from decomposition responses."""
from __future__ import annotations
import argparse,json,re
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl

def object_json(text:str):
    m=re.search(r"\{.*\}",text,re.S)
    if not m:return {}
    try:return json.loads(m.group())
    except json.JSONDecodeError:return {}

def main():
    p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=[]
    for row in read_jsonl(a.responses):
        data=object_json(raw_content(row)); values=[]
        published=data.get('published_total'); computed=data.get('computed_total'); components=data.get('components',[])
        if isinstance(published,(int,float)) and published>0: values=[str(int(published))]
        elif isinstance(computed,(int,float)) and computed>0: values=[str(int(computed))]
        elif isinstance(components,list):
            counts=[x.get('count') for x in components if isinstance(x,dict)]
            if counts and all(isinstance(x,(int,float)) and x>=0 for x in counts): values=[str(int(sum(counts)))]
        copy=dict(row);copy['parsed']=values;out.append(copy)
    a.output.parent.mkdir(parents=True,exist_ok=True);write_jsonl(a.output,out);print(json.dumps({'responses':len(out),'output':str(a.output)},indent=2))
if __name__=='__main__':main()
