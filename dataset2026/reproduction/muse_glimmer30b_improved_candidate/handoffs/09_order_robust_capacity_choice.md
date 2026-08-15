# Muse v23 Capacity Rotated-Choice Margin Gate

- System ID: `muse-v23-capacity-rotated-choice-margin-20260814`
- Exact validation macro-F1: `0.6914375018316073` (v22: `0.6893322386737126`; delta `+0.0021052631578947`).
- Validation `hasCapacity` F1: `0.36082474226804123`; the frozen gate changed seven capacity rows relative to v22.
- Frozen train rule: reuse the same coordinate-derived candidate pool and require at least one agreeing choice across the original ordering and two deterministic rotations; apply only when `answer_mean_margin >= 22.4921875`. On the 69 matching released-train rows, capacity F1 was `0.2560386473429952` for the base, `0.2753623188405797` under strict leave-one-row-out selection, and `0.2898550724637681` under the full-train-frozen policy. The same policy was selected in `68 / 69` folds.
- Validation predictions: `dataset2026/runs/api_smoke/openrouter_muse_capacity_coordinate_choice_rotated_margin_validation_20260814/frozen_evaluation/predictions.jsonl`, SHA-256 `2d81605f644138bca524260256ccf8f55b83c579768d7c4ec38f68723630204a`.
- Test predictions: `dataset2026/runs/api_smoke/openrouter_muse_capacity_coordinate_choice_rotated_margin_test_20260814/frozen_build/predictions.jsonl`, SHA-256 `7b0b727307459f965f89021649eab7737574d3a0661ee662d2d73d99ebd20187`.
- Test ZIP: `dataset2026/runs/api_smoke/openrouter_muse_capacity_coordinate_choice_rotated_margin_test_20260814/frozen_build/v23_submission.zip`, SHA-256 `f38e9aeff337a92a818e407518ea1b0fac75a77f4fe5bdb1f748258d6e30f9ea`; 475 rows, exact key order, zero schema/duplicate errors, ZIP valid.
- Promotion status: preserved validation high-water, **unpromoted**. No active pointer, existing candidate record, v13/v15/v21/v22 artifact, or paper source/PDF was edited.

## Model-call hashes

- Train original-order response: `49af9746d01fb2c3263e0aa77b8b53ad2acdc81e765a1f97b21c111ea7badc45`.
- Train rotated-order response: `0373bbf4d5d9057f536189c2d0ab413b3f7f296e3391ae8a2472df531976d2e9`.
- Validation original-order response: `c4923f993903c3365c70430701d32aa29a4f46d22a486d22b9c71b1e187a4424`.
- Validation rotated pack/response: `8302194c95ee69d866f13fff4e74adee4e28f68d2ba705d130a055416c93cd28` / `770068993189d8f22a2b0d2ce8fa1388db11f2cca7d8a72a801c78c0023be5a6`.
- Test original-order response: `25006f9edc45db50810af72b152e64f59d72b7854a8369136629d8b003620497`.
- Test rotated pack/response: `64f3afd1bb85fc3b18eddf2884ee020877eeb9131560995fe33ecfc4fe5af9f1` / `40225a5e84934fe65941b42ad4710882fe647564b5692737f8d805e0818e7db5`.

## Deterministic final build

```sh
cd /Users/adrianzimmermann/Documents/shk/dataset2026
PYTHONPATH=scripts .venv/bin/python scripts/apply_rotated_choice_margin_gate.py --baseline runs/api_smoke/openrouter_muse_area_twelvesource_nodemo_test_20260813/frozen_build/predictions.jsonl --responses runs/api_smoke/openrouter_muse_capacity_coordinate_choice_logprobs_test_20260813/choice/responses.jsonl runs/api_smoke/openrouter_muse_capacity_coordinate_choice_rotated_margin_test_20260814/responses/rotated.responses.jsonl --relation hasCapacity --feature answer_mean_margin --support 1 --threshold 22.4921875 --output NEW_RUN/predictions.jsonl
PYTHONPATH=scripts .venv/bin/python scripts/create_submission_zip.py NEW_RUN/predictions.jsonl --output NEW_RUN/v23_submission.zip
PYTHONPATH=scripts .venv/bin/python scripts/validate_final_candidate.py NEW_RUN/predictions.jsonl --input official_release_20260808/test.jsonl --zip NEW_RUN/v23_submission.zip --report NEW_RUN/validation_report.json
```
