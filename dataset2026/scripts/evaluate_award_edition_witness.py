#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,re
from collections import Counter,defaultdict
from pathlib import Path
from import_responses import raw_content
from lmkbc_utils import read_jsonl,write_jsonl
def parse(t):
 try:d=json.loads(t)
 except Exception:
  m=re.search(r'\{.*\}',t,re.S)
  try:d=json.loads(m.group()) if m else {}
  except:d={}
 if d.get('received') is not True:return None
 e=str(d.get('edition') or '').strip().casefold();m=re.search(r'(?:19|20)\d{2}(?:[-/]\d{2,4})?',e);return m.group() if m else None
def main():
 p=argparse.ArgumentParser();p.add_argument('responses',type=Path);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);g=defaultdict(list)
 for r in read_jsonl(a.responses):g[(r['SubjectEntity'],r['candidate'])].append(r)
 audit=[];tp=fp=tn=fn=0
 for (s,c),rows in g.items():
  editions=[x for r in rows if (x:=parse(raw_content(r)))];counts=Counter(editions);winner,support=counts.most_common(1)[0] if counts else ('',0);pred=support>=2;truth=bool(rows[0]['gate_label']);bucket='tp' if pred and truth else 'fp' if pred else 'fn' if truth else 'tn';tp+=bucket=='tp';fp+=bucket=='fp';tn+=bucket=='tn';fn+=bucket=='fn';audit.append({'SubjectEntity':s,'candidate':c,'truth':truth,'editions':editions,'winner':winner,'support':support,'accepted':pred,'bucket':bucket})
 prec=tp/(tp+fp) if tp+fp else 0;rec=tp/(tp+fn) if tp+fn else 0;f1=2*prec*rec/(prec+rec) if prec+rec else 0;rep={'pairs':len(g),'tp':tp,'fp':fp,'tn':tn,'fn':fn,'precision':prec,'recall':rec,'f1':f1,'policy':'accept iff >=2 of 3 positive views agree on normalized edition witness','passes':prec>=.85 and rec>=.35,'responses_sha256':hashlib.sha256(a.responses.read_bytes()).hexdigest()};write_jsonl(a.output_dir/'audit.jsonl',audit);(a.output_dir/'report.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
