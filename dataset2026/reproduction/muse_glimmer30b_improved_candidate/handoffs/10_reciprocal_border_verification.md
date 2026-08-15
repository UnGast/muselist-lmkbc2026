# Muse v24 Unanimous Reciprocal-Border Verifier

- System ID: `muse-v24-unanimous-reciprocal-border-verifier-20260814`.
- Exact validation macro-F1: `0.6915988246789556` (v23: `0.6914375018316073`; delta `+0.0001613228473483`).
- Validation `countryLandBordersCountry` F1: `0.9952912199362504` (v23: `0.9941643323996265`). The frozen rule added `South Ossetia` to Russia and `Palestine` to Jordan.
- Train gate: graph-derived atomic pair verification with three fixed roles and strict unanimous `3 / 3` acceptance reached `24 TP / 0 FP / 8 TN / 0 FN`, precision `1.0`, recall `1.0`, and unanimously rejected the sole false train reciprocal candidate (Qatar–United Arab Emirates).
- Candidate generation and prompting used only prior model predictions and entity pairs. No gold labels, scores, evaluator output, retrieval, web data, external facts, or second neural model entered prompts.

## Validation artifact

- Predictions: `dataset2026/runs/api_smoke/openrouter_muse_border_pair_verifier_validation_20260814/frozen_evaluation/predictions.jsonl`.
- Prediction SHA-256: `6c85ee890ed5dd79738a884e5a593cde80923a716d7c00cc488cfeff1e240b03`.
- Score-report SHA-256: `4c0ed2943c85f3bb2fac089df42f6d7b36abafe8c9c06760e07732fd740fdbdd`.

## Test artifact

- Predictions: `dataset2026/runs/api_smoke/openrouter_muse_border_pair_verifier_test_20260814/frozen_build/predictions.jsonl`.
- Prediction SHA-256: `325c296a92d57264c2cd7fd4db8816a8d116c0a6b4a51ffef8abef644a2d4e3c`.
- ZIP: `dataset2026/runs/api_smoke/openrouter_muse_border_pair_verifier_test_20260814/frozen_build/v24_submission.zip`.
- ZIP SHA-256: `1af613c7b50a71b8fef76a3d551f4db73e75ee7802c53705a4060876d1d94adf`.
- Verification-report SHA-256: `8496006b3a8b3cf2eb9a271783843408b4aff433de9c4a137e1b821e2e05c56a`; 475 rows in exact official order, 475 unique keys, zero schema errors, zero exact duplicate-object rows, valid ZIP.
- The frozen method accepted all seven test reciprocal candidates. Six also expose alternate country-name surfaces already present under a different string (`China`/`People's Republic of China`, `Ivory Coast`/`Côte d'Ivoire`, `Democratic Republic of Congo`/`Democratic Republic of the Congo`); this is recorded transparently and was not post-hoc altered without test labels.

## Model-call hashes

- Train pack / response / gate report: `83b0081fd7588d4956033ef1c8396dafc2a3c5e0a68433dddd80c50d5de2f56f` / `f6268903d9b00b44000fb136799b0c450734e03732949ec50c883f6e678708d7` / `dd42ceb8f61da0ac323883471a983dd52af86549d4756fe44978e30c1e61e47e`.
- Validation method freeze / pack / response: `67b206001e66b1118c5bbb942af974ea0ee827fe86710c240590c6aea0a95c1d` / `d839ef5ff2a2716cef69c47a59c7e0744870a281340c4f730af1562f03a3ac18` / `6097fea060d9bd48e4dbce8f1a1c0c7ad1a182e1eddfbc84b044c1e0e4ee10c1`.
- Test method freeze / pack / response: `0ddc36979cc2119eec6c63b91c09c5138c1d3e4ca40df17b80b580f45de5989e` / `e9eefec1eb6d35ce7147969999f5fc8756cb80c46250301a6433331944dd0d2f` / `9a2ac7259e8548e013452a33a066ef76bfddd1887c5628000816e464f143d722`.

## Deterministic final build

```sh
cd /Users/adrianzimmermann/Documents/shk/dataset2026
PYTHONPATH=scripts /opt/homebrew/bin/python3 scripts/apply_unanimous_border_pair_gate.py --baseline runs/api_smoke/openrouter_muse_capacity_coordinate_choice_rotated_margin_test_20260814/frozen_build/predictions.jsonl --responses runs/api_smoke/openrouter_muse_border_pair_verifier_test_20260814/pairs.responses.jsonl --output-dir NEW_RUN/frozen_build
PYTHONPATH=scripts /opt/homebrew/bin/python3 scripts/create_submission_zip.py NEW_RUN/frozen_build/predictions.jsonl --output NEW_RUN/frozen_build/v24_submission.zip
PYTHONPATH=scripts /opt/homebrew/bin/python3 scripts/validate_final_candidate.py NEW_RUN/frozen_build/predictions.jsonl --input official_release_20260808/test.jsonl --zip NEW_RUN/frozen_build/v24_submission.zip --report NEW_RUN/frozen_build/validation_report.json
```

Promotion status: **preserved validation high-water, unpromoted**. The target remains `>=0.70`; no active pointer, paper source/PDF, v13/v15/v23 artifact, `FINAL_CANDIDATE.md`, or existing candidate record was edited.
