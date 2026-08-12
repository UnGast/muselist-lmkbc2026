#!/usr/bin/env python3
"""Measure candidate-pool coverage with an explicitly non-deployable train oracle."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from lmkbc_utils import canonical_objects,evaluate_matching_predictions,read_jsonl,write_jsonl
def main():
 p=argparse.ArgumentParser();p.add_argument('--pool',type=Path,required=True);p.add_argument('--gold',type=Path,required=True);p.add_argument('--relation',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True);gold_rows=list(read_jsonl(a.gold));gold={r['SubjectEntity']:set(canonical_objects(r)) for r in gold_rows if r.get('Relation')==a.relation};pool=[r for r in read_jsonl(a.pool) if r.get('Relation')==a.relation and r.get('SubjectEntity') in gold];oracle=[];audit=[]
 for r in pool:
  s=r['SubjectEntity'];vals=canonical_objects(r);hits=[v for v in vals if v in gold[s]];oracle.append({'SubjectEntity':s,'Relation':a.relation,'ObjectEntities':hits[:1]});audit.append({'SubjectEntity':s,'candidates':vals,'gold':sorted(gold[s]),'hits':hits})
 op=a.output_dir/'oracle.non_candidate.predictions.jsonl';write_jsonl(op,oracle);write_jsonl(a.output_dir/'audit.jsonl',audit);report={'relation':a.relation,'rows':len(pool),'candidate_values':sum(len(canonical_objects(r)) for r in pool),'rows_with_candidates':sum(bool(canonical_objects(r)) for r in pool),'rows_with_gold_in_pool':sum(bool(r['hits']) for r in audit),'pool_as_predictions':evaluate_matching_predictions(pool,gold_rows)[a.relation],'oracle':evaluate_matching_predictions(oracle,gold_rows)[a.relation],'oracle_predictions':str(op)};(a.output_dir/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
