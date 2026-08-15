# Unpromoted handoff: Muse v15 + stock support-2 + award identity pruning

- System ID: `muse-v15-stock-support2-award-identity`
- Exact validation macro-F1: `0.6737603572630015`
- Validation predictions: `rebuild_validation/predictions.jsonl`
- Validation predictions SHA-256: `079d0bf0d8392a7d22d2c1c86f99abc21308d5c82aa05ca6627fabed696a9086`
- Test predictions: `../candidate_muse_v15_stock_support2_award_identity_test_20260812/predictions.jsonl`
- Test predictions SHA-256: `fb5ae4a757a5dd7d72e0e66802ee28955c32d30ecc23952d6c69d36c5b5a3f77`
- Test ZIP: `../candidate_muse_v15_stock_support2_award_identity_test_20260812/submission.zip`
- Test ZIP SHA-256: `0e12ab39a8c2f1f8e08548118eea15b9eb1997681dea9f2f4e9b6938a27bd444`
- Test validation: 475 rows, exact official input order, zero schema errors, ZIP payload valid.
- Promotion status: **unpromoted isolated checkpoint**. The protected v15 artifacts, `FINAL_CANDIDATE.md`, paper sources/PDFs, candidate records, and active pointer were not changed. Active-pointer SHA-256 remained `e385e568e1c8aaa4fb23d2d3ed52c5cd315eea415de6ebf67c4562640a2742b8`.

## Frozen method

1. Start from the preserved v15 prediction for the split.
2. Stock: for every stock row, ask Muse Glimmer 30B three target-independent secondary-listing views (`annual_report`, `market_data`, `security_master`), excluding the existing primary exchange. Append an exchange only when at least two of three views return the same normalized exchange. This rule was selected on released train, where stock F1 rose from `0.755` to `0.771`.
3. Awards: send the complete predicted name list for each award row to one award-title-blind identity-resolution call. For each returned duplicate-index group, retain the lowest-index name and remove later aliases. This rule was frozen on released train, where award F1 rose from `0.5700758697406565` to `0.571315983234795` with no award-row regression.
4. On validation, stock F1 became `0.8333333333333333`; award F1 became `0.2432995096751096`. Full macro-F1 became `0.6737603572630015`.

## Model-call artifacts and hashes

| Split / component | Pack SHA-256 | Response SHA-256 |
|---|---|---|
| Train stock | `baa567543f5d8e2006978161a3191def4d85e69a7727fba87cbbf8fb548f22ac` | `c7a4ff6d66b9003d3f5d44a8d7cfcdfb54960341d4fec5f50750c8a7676c7ef6` |
| Validation stock | `6cfdcafb52fafedc764593bf680bde704941ae3a214b76a9d3b9c2f2cf1d7076` | `546a27c057c96d3bae7f96ee4a826b0ada4ebc4b62a9d31c947d7a9f730ecec9` |
| Test stock | `e37572d805813466eaf82ecd03622076ad68d9610ccbcc5bd8ae891c28c2de30` | `11f273e94a6c15f60a5c9fa2bee9b5131566e7c070a3f100d83b3cefcc9f3bb2` |
| Train award identity | `34f65e4838609b9fbbef3cd0ae7c0537d74d44640c5429e6708968c125062dda` | `68ab670a8ae35ea87e7735b1fe84d11ac27c35d09eaabf337bc0c6044eefd683` |
| Validation award identity | `7e8b6473b87d2db8bdc0b637d06ad962422b5c166e25a12f92875a28d4fceedc` | `1b22669e5c60858cb44eb6221304e3b53e07e383519ce7ff63e1e9ccc0df1aec` |
| Test award identity | `c5ce8e32cf79ad242fa2a3a0b6e919d1337dbdd82228361ffee59c64d1d0dc8f` | `ae8c597267289d1ccdb43d456c08520e3d2d5b5f2bebc506a735d96e33acdb84` |

## Deterministic validation rebuild

Run from `dataset2026/`:

```bash
PYTHONPATH=scripts .venv/bin/python scripts/replace_prediction_component.py \
  --baseline runs/reproduce_v15_award_list/validation.jsonl \
  --component runs/api_smoke/openrouter_muse_stock_secondary_listings_validation_20260812/frozen_support2_evaluation/union_min2.predictions.jsonl \
  --relation companyTradesAtStockExchange \
  --output runs/api_smoke/candidate_muse_v15_stock_support2_award_identity_handoff_20260812/rebuild_validation/stock_applied.jsonl

PYTHONPATH=scripts .venv/bin/python scripts/replace_prediction_component.py \
  --baseline runs/api_smoke/candidate_muse_v15_stock_support2_award_identity_handoff_20260812/rebuild_validation/stock_applied.jsonl \
  --component runs/api_smoke/openrouter_muse_award_within_row_identity_validation_20260812/evaluation/predictions.jsonl \
  --relation awardWonBy \
  --output runs/api_smoke/candidate_muse_v15_stock_support2_award_identity_handoff_20260812/rebuild_validation/predictions.jsonl
```

The rebuilt validation prediction is byte-identical to the scored checkpoint.
