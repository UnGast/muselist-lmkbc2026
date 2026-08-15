# Muse v19 Award Dual-Witness Handoff

- System ID: `muse-v19-stock-support2-award-identity-geographic-source-semantic-consensus-dual-witness-capacity-coordinate-support1-union`
- Validation macro-F1: `0.6752603558255885`
- Previous v18 high water: `0.6752440849584005`
- Delta: `+0.0000162708671880`
- Award macro-F1: `0.24788277473133022` (v18: `0.24710990853989445`)
- Validation predictions: `dataset2026/runs/api_smoke/openrouter_muse_award_dual_witness_fullpool_validation162_20260813/full_candidate.predictions.jsonl`
- Validation prediction SHA-256: `0b2dccb885df8dcbe528d4b86c192dc391f7cd405ea9dee11f0bd3477a72fb4e`
- Test ZIP: **not built**; the full rich-15 candidate-source universe is not yet available on test, so a smaller test pool would not reproduce the frozen candidate universe.
- Promotion status: **unpromoted**, below `0.70`; active pointers and protected paper/candidate artifacts unchanged.

## Frozen method

For every gold-free direct-source candidate not conservatively identity-matched to the protected base:

1. Three independent roles reconstruct an exact award edition; require `2 / 3` positive views agreeing on the normalized year/season.
2. Three rotated views select among the target award, two deterministic award-title decoys, and `NONE`; require target support `2 / 3`.
3. Add only candidates passing both gates, followed by unchanged conservative identity deduplication.

On all 101 released-train candidates, the frozen policy accepted 23 additions and raised award F1 from `0.5700758697406565` to `0.5747354148429296`, with three awards improving and two declining. On validation it accepted 18 additions and produced the score above.

## Model-call hashes

Train:

- Edition pack / responses: `2f04724a30a76abf6fa286f8c6e4fe440c2fe35ce79e0b4fc3813ffd20e0eb7a` / `1a957fad8f485c1b5b7e47bb574091b3207e7d3be2663c10c5602c961b63c54e`
- Reverse pack / responses: `1702c1625df341a10db2e88223838c335bc4f6b062fdef045500425c8de58838` / `79257d2b4713fb4a78aebc6a86882462638206f72d80d7161892caa80e66b1c6`

Validation:

- Edition pack / responses: `fb28f7879f7f7a6ba1ff395ab5ea6258ef76b65509b6bc1c9e3322dd0a66bc5a` / `f979589d0e70f2cac6cdb413a668814029cb4c9705dc43577245e12722b5a6e8`
- Reverse pack / responses: `86ae2b004d03f3312061fb2c35ef7aca4862e57bbdb70c6f5e7027aa84c8ed09` / `8aad7169d99ca2a09ccfe6199520050ec6396910bc3ad59894987d4d4b6728d3`

## Deterministic validation rebuild

From `dataset2026/`:

```sh
.venv/bin/python scripts/apply_award_dual_witness_full_pool.py \
  --edition-responses runs/api_smoke/openrouter_muse_award_dual_witness_fullpool_validation162_20260813/edition.responses.jsonl \
  --reverse-responses runs/api_smoke/openrouter_muse_award_dual_witness_fullpool_validation162_20260813/reverse.responses.jsonl \
  --base runs/api_smoke/openrouter_muse_award_source_semantic_provider_consensus_validation3_20260813/full_candidate.predictions.jsonl \
  --gold official_release_20260808/val.jsonl \
  --output-dir NEW_EMPTY_AWARD_OUTPUT_DIRECTORY

.venv/bin/python scripts/merge_predictions.py \
  --default runs/api_smoke/openrouter_muse_award_source_semantic_provider_consensus_validation3_20260813/full_candidate.predictions.jsonl \
  --relation awardWonBy=NEW_EMPTY_AWARD_OUTPUT_DIRECTORY/predictions.jsonl \
  --input official_release_20260808/val.jsonl \
  --gold official_release_20260808/val.jsonl \
  --output NEW_FULL_VALIDATION_PREDICTIONS.jsonl
```
