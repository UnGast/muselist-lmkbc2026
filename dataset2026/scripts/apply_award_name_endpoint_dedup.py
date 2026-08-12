#!/usr/bin/env python3
"""Conservatively deduplicate names sharing exact first/last tokens with middle expansion."""

from __future__ import annotations

import argparse, hashlib, json
from pathlib import Path
from lmkbc_utils import canonical_objects, evaluate_matching_predictions, load_official_evaluator, normalize_string, read_jsonl, write_jsonl


def tokens(value: str) -> list[str]:
    return normalize_string(value).split()


def same_endpoint_expansion(left: str, right: str) -> bool:
    a, b = tokens(left), tokens(right)
    if len(a) < 2 or len(b) < 2 or a == b:
        return False
    if a[0] != b[0] or a[-1] != b[-1]:
        return False
    short, long = (a, b) if len(a) < len(b) else (b, a)
    if len(short) != 2:
        return False
    # The shorter form must be an ordered subsequence of the longer full name.
    cursor = iter(long)
    return all(any(token == candidate for candidate in cursor) for token in short)


def main() -> None:
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    base=[r for r in read_jsonl(a.base) if r.get('Relation')=='awardWonBy'];selected=[];changes=[]
    for row in base:
        values=canonical_objects(row);keep=[];removed=[]
        for value in values:
            if any(same_endpoint_expansion(value, prior) for prior in keep): removed.append(value)
            else: keep.append(value)
        selected.append({'SubjectEntity':row['SubjectEntity'],'Relation':'awardWonBy','ObjectEntities':keep})
        if removed: changes.append({'SubjectEntity':row['SubjectEntity'],'removed':removed})
    output=a.output_dir/'predictions.jsonl';write_jsonl(output,selected);write_jsonl(a.output_dir/'changes.jsonl',changes)
    gold=[r for r in read_jsonl(a.gold) if r.get('Relation')=='awardWonBy'];ev=load_official_evaluator();gold_by={r['SubjectEntity']:r for r in gold};deltas=[]
    for old,new in zip(base,selected):
        truth=gold_by[old['SubjectEntity']];o=ev.evaluate_per_sr_pair([old],[truth],ev.RELATION_TYPE)[0]['f1'];n=ev.evaluate_per_sr_pair([new],[truth],ev.RELATION_TYPE)[0]['f1'];deltas.append({'SubjectEntity':old['SubjectEntity'],'delta':n-o})
    b=evaluate_matching_predictions(base,gold)['awardWonBy'];s=evaluate_matching_predictions(selected,gold)['awardWonBy']
    report={'policy':'drop later name only when the shorter form has exactly two tokens and its exact normalized first/last tokens match the longer name endpoints','base':b,'selected':s,'changed_rows':len(changes),'removed':sum(len(x['removed']) for x in changes),'per_subject_deltas':deltas,'passes':s['macro-f1']>b['macro-f1'] and all(x['delta']>=0 for x in deltas),'base_sha256':hashlib.sha256(a.base.read_bytes()).hexdigest(),'predictions_sha256':hashlib.sha256(output.read_bytes()).hexdigest()};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
