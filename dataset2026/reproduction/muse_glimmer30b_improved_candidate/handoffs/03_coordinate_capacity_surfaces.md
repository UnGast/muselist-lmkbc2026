# Muse v17 Coordinate-Surface Candidate Handoff

- System ID: `muse-v17-stock-support2-award-identity-geographic-capacity-coordinate-support1-union`
- Validation macro-F1: `0.6752393305952981`
- Previous high water: `0.6738358218233682`
- Delta: `+0.0014035087729299`
- Capacity macro-F1: `0.3127147766323024` (v16 base: `0.30584192439862545`)
- Validation predictions: `dataset2026/runs/api_smoke/openrouter_muse_capacity_tenant_chain_validation_frozen_20260813/coordinate_surface_rebuild_clean/support1_union.predictions.jsonl`
- Validation prediction SHA-256: `deacd3658c0e8e4d16edf0ce593a818d09720405d98e420cde22c48a1c0632e5`
- Test predictions: `dataset2026/runs/api_smoke/openrouter_muse_capacity_coordinate_surface_test_frozen_20260813/frozen_build/support1_union.predictions.jsonl`
- Test prediction SHA-256: `524526303296d69432395c707497c15a93812f68f0f57b404225d88b0dbc266d`
- Test ZIP: `dataset2026/runs/api_smoke/openrouter_muse_capacity_coordinate_surface_test_frozen_20260813/frozen_build/submission.zip`
- Test ZIP SHA-256: `d5f3f086f36380ce8e1058b58a62ce7da676836b1f4508722f3fd3e66d7b6fe1`
- Test gate: 475 rows, exact input-key order, 0 schema errors, 0 duplicate-object rows, valid ZIP.
- Promotion status: **unpromoted**; active pointers, existing candidates, v13/v15 artifacts, and paper artifacts are unchanged.

## Frozen method

The coordinate-surface policy was frozen on released train before validation. For each validation capacity subject, it reconstructs coordinates, independently queries the coordinate-keyed registry, map-linked infobox, and geocoded facility-register surfaces, then applies the predeclared support-1 union. This coordinate-only policy is independently eligible; it does not depend on the subsequently evaluated tenant layer.

The separately frozen tenant replacement scored `0.6745375762093332`, below this candidate, and remains preserved as a rejected layer rather than being used.

## Model-call artifact hashes

- Coordinate pack: `12196f69d6ec4864b3e0cff1c3d32dc079543caac1fc46ea6cccda9d22276501`
- Coordinate responses: `d70f7cd2e71200ced87eb3e1e327c70af2d2066f71aad4065a16e7e5a8ac81d4`
- Original coordinate-registry capacity pack: `98b0a4da2c296ccab2c05a13bc6aa0f39fe12ad415c2d2c2ddaca6aa3b0bbd8e`
- Original coordinate-registry capacity responses: `d102eb65d49972423caa39d5de44937cbe88fe403ec596a79103192f29e8f0e5`
- Independent surface pack: `6fecd51805ac2abcd228b61b2bf6d74e1b45d05e8b3512ec6b8ff8ad2227de01`
- Independent surface responses: `693fb08370703f8765431ae3852542a5ff96c6720b6f3d5c97f2fb677e0c32bd`

Matching test calls:

- Inherited v16 geographic award pack: `321ae71c52174a19a0461194d66e8e0c211d78fae72919e905253a613b04d3d7`
- Inherited v16 geographic award responses: `051273c39fda87f57e4cddec1b6f9dbbd31a8355c684054024dc922b301c3398`
- Coordinate pack: `a531bfa5d818f283fd93f952516f5154b6f28080f71a7588d093155a9ad7234d`
- Coordinate responses: `13553129659ac11450de3245fb8eab42725583ed85db2a569f6940dc8f2c94f2`
- Original coordinate-registry capacity pack: `2e7e8c5b682c46e535f9cd8badb1fc0897123b893ed7076a44a2fce3da8bb9ee`
- Original coordinate-registry capacity responses: `8be9a782b1414bd5c05a8216e34bb04bd14d1c9195ca83245e2aadbc849e789c`
- Independent surface pack: `d4222b798e399ec6feb0bfb2c6d26168fd752a8e269ec440d34bbd2f2eafd3fb`
- Independent surface responses: `97f85dc942dc505fecddeadf4e7eb04ff2600e75c380088849953bd2c19a0e7f`

One initial test attempt lacked loaded credentials and produced only HTTP 401 records, not model completions. It is preserved but excluded from the system at `openrouter_muse_award_geographic_partition_test_frozen_20260812/geographic.responses.jsonl` with SHA-256 `9799085c470141c94d2c08658011a5059a448a2aefe1a12ccb1599cee6d3762c`.

## Deterministic rebuild

Run from `dataset2026/`:

```sh
.venv/bin/python scripts/evaluate_muse_capacity_coordinate_surfaces.py \
  --original runs/api_smoke/openrouter_muse_capacity_tenant_chain_validation_frozen_20260813/original_capacity.responses.jsonl \
  --surfaces runs/api_smoke/openrouter_muse_capacity_tenant_chain_validation_frozen_20260813/surfaces.responses.jsonl \
  --base runs/api_smoke/candidate_muse_v16_award_geographic_union_handoff_20260812/rebuild_validation/predictions.jsonl \
  --gold official_release_20260808/val.jsonl \
  --output-dir NEW_EMPTY_OUTPUT_DIRECTORY
```

The clean rebuild reproduced the prediction SHA-256 byte-for-byte.

For the matching test split, first rebuild the inherited v16 test base using the frozen award union, then run:

```sh
.venv/bin/python scripts/evaluate_muse_capacity_coordinate_surfaces.py \
  --original runs/api_smoke/openrouter_muse_capacity_coordinate_surface_test_frozen_20260813/original_capacity.responses.jsonl \
  --surfaces runs/api_smoke/openrouter_muse_capacity_coordinate_surface_test_frozen_20260813/surfaces.responses.jsonl \
  --base runs/api_smoke/candidate_muse_v16_award_geographic_union_test_20260813/predictions.jsonl \
  --output-dir NEW_EMPTY_TEST_OUTPUT_DIRECTORY

.venv/bin/python scripts/create_submission_zip.py \
  NEW_EMPTY_TEST_OUTPUT_DIRECTORY/support1_union.predictions.jsonl \
  --output NEW_EMPTY_TEST_OUTPUT_DIRECTORY/submission.zip
```
