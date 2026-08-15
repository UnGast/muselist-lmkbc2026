# Muse v18 Award Source-Semantic Consensus Handoff

- System ID: `muse-v18-stock-support2-award-identity-geographic-source-semantic-consensus-capacity-coordinate-support1-union`
- Validation macro-F1: `0.6752440849584005`
- Previous v17 high water: `0.6752393305952981`
- Delta: `+0.0000047543631024`
- Award macro-F1: `0.24710990853989445` (v17: `0.2468840762925304`)
- Validation predictions: `dataset2026/runs/api_smoke/openrouter_muse_award_source_semantic_provider_consensus_validation3_20260813/full_candidate.predictions.jsonl`
- Validation prediction SHA-256: `5d05a1c8bb38ca2d5d3940680960ac9b08deb0689cfe4173ec642f2054a12dab`
- Validation gate: `475` rows, `475` unique subject-relation keys, all six relations present.
- Test ZIP: **not built**. The matching rich-15 candidate-source universe does not yet exist on test; constructing a smaller, non-parity pool would not reproduce the frozen system.
- Promotion status: **unpromoted**. The score is a new legal high water but remains below the user-required `0.70`; active pointers, protected v13/v15/v17 artifacts, and paper artifacts were not edited.

## Frozen method

The full-pool train method first verifies every candidate absent from the protected award roster via an exact edition and concrete issuer-record round trip. It rejects generic Wikipedia/list/table source keys and conservative same-identity duplicates. On full released train this accepted 12 additions and raised award F1 from `0.5700758697406565` to `0.5708048489077179`.

The second frozen gate reruns only those accepts through the same Muse model on DeepInfra, Together, and Fireworks and requires source-semantic acceptance from at least two providers. It retained eight train additions and raised award F1 further to `0.5718761989013312`. On validation it retained Pete Seeger and Warren Buffett for Presidential Medal of Freedom, producing the score above.

## Model-call hashes

Full train:

- Pack: `c0f4041966794668fe2d084a917dd60cc8e6c3123a31d691a73342d747940e0c`
- DeepInfra responses: `59fb7d63b0268ac6d286370a95bbb2b3985769ab950a01de730e8f2f7d0fbecd`
- Accepted-12 consensus pack: `47cc77e53cd37976792502e3ab790b637b34ec6c5ce10cab499423769bb4cbab`
- Together responses: `4fbed54fb6e1409a8ddf6bc82da3fe6252b1ec9b2f8ec81459371a9433060776`
- Fireworks responses: `0ef274ef41e15094361523f54cf8ad30ebc8e098214fb34b0ade3a12f01023b0`

Validation:

- Full candidate pack: `f04427406ca90e7924466a0941139c6c316dbe872d9bf48cb375d4927a6fb267`
- DeepInfra responses: `d9586a15c342c95642973bc6e1997285c134df17bd1f13f179841ccac8578735`
- Accepted-3 consensus pack: `ccc5bd30538bc1defc8e8ed9e64a548a8277952303811b40bc078da8ce0bf734`
- Together responses: `634b333d4548a82a050ca0d3e967c269c7f71ba17931583c496821b398e6d0f0`
- Fireworks responses: `223f7f69098eb1e8d9960f86c0cc3a3fa91918cf21b54d29b621cc7f774da175`

## Deterministic validation rebuild

From `dataset2026/`:

```sh
.venv/bin/python scripts/apply_award_source_semantic_provider_consensus.py \
  --responses runs/api_smoke/openrouter_muse_award_source_semantic_roundtrip_validation_frozen_20260813/validation.responses.jsonl \
  --responses runs/api_smoke/openrouter_muse_award_source_semantic_provider_consensus_validation3_20260813/together.responses.jsonl \
  --responses runs/api_smoke/openrouter_muse_award_source_semantic_provider_consensus_validation3_20260813/fireworks.responses.jsonl \
  --base runs/api_smoke/openrouter_muse_capacity_tenant_chain_validation_frozen_20260813/coordinate_surface_rebuild_clean/support1_union.predictions.jsonl \
  --minimum-support 2 \
  --gold official_release_20260808/val.jsonl \
  --output-dir NEW_EMPTY_AWARD_OUTPUT_DIRECTORY

.venv/bin/python scripts/merge_predictions.py \
  --default runs/api_smoke/openrouter_muse_capacity_tenant_chain_validation_frozen_20260813/coordinate_surface_rebuild_clean/support1_union.predictions.jsonl \
  --relation awardWonBy=NEW_EMPTY_AWARD_OUTPUT_DIRECTORY/predictions.jsonl \
  --input official_release_20260808/val.jsonl \
  --gold official_release_20260808/val.jsonl \
  --output NEW_FULL_VALIDATION_PREDICTIONS.jsonl
```
