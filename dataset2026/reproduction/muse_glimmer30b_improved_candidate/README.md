# Improved MuseList candidate: exact replay and fresh-call audit

This bundle preserves the improved test candidate described in the paper. It
extends the previously submitted system (Codabench macro-F1 0.6663), reaches
0.6915988246789556 macro-F1 on the released validation split, and received
displayed hidden-test macro-F1 0.6700 as Codabench submission 890031. Private
test labels remain unavailable; the downloaded scoring output provides
aggregate precision, recall, and F1 for each relation.  The immediately
preceding submitted parent scores 0.6711; its only displayed relation-level
difference is higher land-border F1 (.9731 versus .9652).

The method uses one neural model, `meta/muse-glimmer-30b`. DeepInfra,
Together, and Fireworks are serving routes for the same model, not additional
models. No prompt uses validation labels, test labels, evaluator output,
retrieval, browsing, or external factual files.

## Byte-exact offline reconstruction

From a clean repository checkout:

```bash
bash reproduce_improved_submission.sh /tmp/muselist-improved-replay
```

The first run creates the pinned Python 3.12 replay environment if needed. It
reconstructs the scored ancestor from archived raw responses, applies every
accepted semantic stage with the archived responses and released
deterministic transformers, restores official order, validates all 475 rows,
and writes `/tmp/muselist-improved-replay/submission.zip`. The command ends in
`Complete archived-response reconstruction: PASS` only when both the final
prediction file and ZIP match the frozen candidate byte for byte.

`checkpoints/` contains independently inspectable outputs. `archived_runs/`
contains the canonical prompt packs, raw responses, manifests, intermediate
components, and reports. `handoffs/` records train-side policy selection and
target-split transfer for each semantic stage. File digests are kept in those
machine-readable records, not repeated in the paper.
`codabench_result.json` records the externally observed exact aggregate score,
displayed relation metrics, immediate-parent comparison, and submission
metadata; it contains no private labels or inferred scores.

## Re-executing all improved-stage model calls

Hosted inference is procedurally reproducible but not byte-deterministic. To
print the complete 2,917-call plan without making network requests:

```bash
python3 dataset2026/reproduction/muse_glimmer30b_improved_candidate/rerun_model_calls.py \
  --output-dir /tmp/muselist-fresh-calls \
  --plan-only
```

To execute it, provide credentials only through the environment:

```bash
export LMKBC_API_BASE=https://openrouter.ai/api/v1
export LMKBC_API_KEY='...'
python3 dataset2026/reproduction/muse_glimmer30b_improved_candidate/rerun_model_calls.py \
  --output-dir /tmp/muselist-fresh-calls \
  --workers 4 \
  --resume
```

Never write a credential into this repository. The call manifest forces the
Muse model, temperature zero, the recorded token ceilings, explicit provider
routes, and disabled provider fallback. One archived area pack contains an
obsolete Gemma label from its exporter; the fresh driver deliberately
overrides every pack to Muse, matching the actual archived response metadata.

Fresh outputs may differ because the hosted serving revision and numerical
execution are not immutable. The historical score claim is therefore tied to
the exact archived replay, while fresh calls are an independent procedural
replication and robustness check.

## Semantic lineage

1. Secondary stock-listing consensus and award identity pruning
2. Geographic award shards
3. Coordinate-conditioned capacity surfaces
4. Source-semantic award consensus across three serving routes
5. Dual-witness award verification
6. Given-name award consensus
7. Capacity answer-token confidence
8. Twelve-surface area choice
9. Order-robust capacity choice
10. Unanimous reciprocal-border verification

The paper uses these names rather than historical experiment numbers.
