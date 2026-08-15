# Muse v21 Capacity Log-Probability Gate Handoff

- System ID: `muse-v21-v20-plus-coordinate-candidate-choice-fireworks-final-logprob-gate`
- Exact validation macro-F1: `0.6830164492000284`
- Previous high water (v20): `0.6752971509544144`
- Delta: `+0.0077192982456140`
- Capacity macro-F1: `0.35051546391752575`
- Validation predictions: `runs/api_smoke/openrouter_muse_capacity_coordinate_choice_logprobs_validation_20260813/frozen_evaluation/predictions.jsonl`
- Validation prediction SHA-256: `2d4128b83a1b46abd1d26b447eb1ebced5f4327640f807e2510b58f5140e3d22`
- Test predictions: `runs/api_smoke/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813/frozen_build/predictions.jsonl`
- Test prediction SHA-256: `282ecd99c5bc376d247bedc77375ba3942c2b5c2bdbcf01add6567cb90f2c18d`
- Test ZIP: `runs/api_smoke/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813/frozen_build/v21_submission.zip`
- Test ZIP SHA-256: `1476cc8881ac3fe72e5dc2d20d9ec5d96b342909e24473951a2eebabc98566f5`
- Test gate: 475 rows, exact input-key order, zero schema errors, zero duplicate-object rows, valid ZIP.
- Promotion status: **unpromoted**; v20, active pointers, candidate records, v13/v15 artifacts, and paper artifacts are unchanged.

## Frozen method

For capacity rows with a strict coordinate identity and at least two candidates in the split-parity 13-source pool, Muse selects at most one supplied value. Inference is pinned to Fireworks with reasoning effort `minimal`, temperature `0`, provider fallback disabled, and completion token log-probabilities enabled. Replace the existing capacity prediction only when the final JSON is a strict in-pool singleton and the log-probability of the final-channel nonempty-list decision token is at least `-0.0001`.

The threshold was frozen on released train. Strict leave-one-row-out selection improved the 69-row coordinate-matched capacity slice from `0.2560386473429952` to `0.2608695652173913`; threshold `-0.0001` was independently selected in `68 / 69` folds. On validation the frozen rule changed 24 rows and improved overall macro-F1 to the score above. No validation gold, scores, or evaluator output appeared in any model payload.

## Model-call hashes

- Released-train responses with log-probabilities: `49af9746d01fb2c3263e0aa77b8b53ad2acdc81e765a1f97b21c111ea7badc45`
- Released-train cross-fit report: `a90c71bc0c2a435c6507c6be46c16760559b1fa7087a892cfce591965241df01`
- Validation pack: `58a647923fc51a5da9d221f55044d2db95462da5ddfd71e42c6908c02193a75c`
- Validation responses: `c4923f993903c3365c70430701d32aa29a4f46d22a486d22b9c71b1e187a4424`
- Test pack: `05c49e30b6c58c3d6e23e90f6dd1e2eee0d9d1c048e3da5ed4d09b99286b1136`
- Test responses: `25006f9edc45db50810af72b152e64f59d72b7854a8369136629d8b003620497`

## Deterministic build commands

From `dataset2026/`, after recreating the split-parity source report and choice pack from the paths recorded in their manifests:

```sh
.venv/bin/python scripts/apply_capacity_choice_logprob_gate.py \
  --base runs/api_smoke/openrouter_muse_award_given_name_partition_provider_consensus_validation_20260813/full_candidate.predictions.jsonl \
  --responses runs/api_smoke/openrouter_muse_capacity_coordinate_choice_logprobs_validation_20260813/choice/responses.jsonl \
  --threshold -0.0001 \
  --gold official_release_20260808/val.jsonl \
  --output-dir NEW_EMPTY_VALIDATION_DIRECTORY

.venv/bin/python scripts/apply_capacity_choice_logprob_gate.py \
  --base runs/api_smoke/openrouter_muse_award_given_name_partition_provider_consensus_test_20260813/v20_test.predictions.jsonl \
  --responses runs/api_smoke/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813/choice/responses.jsonl \
  --threshold -0.0001 \
  --output-dir NEW_EMPTY_TEST_DIRECTORY

.venv/bin/python scripts/create_submission_zip.py \
  NEW_EMPTY_TEST_DIRECTORY/predictions.jsonl \
  --output NEW_EMPTY_TEST_DIRECTORY/v21_submission.zip
```
