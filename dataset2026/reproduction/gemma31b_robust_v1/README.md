# Gemma 31B Robust Candidate Reconstruction

System ID: `lmkbc2026-gemma31b-robust-v1`

This directory freezes the method and the complete fresh 2026-08-05 validation/test response bundles. It supports two distinct claims:

1. **Procedure reproduction:** query the declared SCADS Gemma endpoint again from official input and run every downstream step.
2. **Byte reproduction:** use the archived fresh responses to recreate the recorded predictions and deterministic ZIP exactly.

Fresh sampled responses are not promised to be byte-identical because the remote endpoint exposes no immutable model revision or controllable random seed. All deterministic processing after responses is byte-reproducible.

## Fresh Inference

Set `LMKBC_API_BASE`, `LMKBC_API_KEY`, and, if required by the endpoint, `LMKBC_MODEL`. From the repository root:

```bash
.venv/bin/python scripts/run_fresh_gemma_pipeline.py \
  --split validation \
  --output-dir runs/fresh_gemma_validation

.venv/bin/python scripts/run_fresh_gemma_pipeline.py \
  --split test \
  --output-dir runs/fresh_gemma_test
```

The command exports all packs, makes every model call, automatically re-queries missing/error/blank calls, verifies one response per request, parses and aggregates outputs, applies frozen relation rules, validates rows/order/schema, and builds a deterministic one-member ZIP.

## Exact Archived-Response Reconstruction

```bash
.venv/bin/python scripts/run_fresh_gemma_pipeline.py \
  --split validation \
  --responses-dir reproduction/gemma31b_robust_v1/archived/validation/packs \
  --output-dir runs/rebuild_gemma_validation

.venv/bin/python scripts/run_fresh_gemma_pipeline.py \
  --split test \
  --responses-dir reproduction/gemma31b_robust_v1/archived/test/packs \
  --output-dir runs/rebuild_gemma_test
```

Expected test hashes:

- `predictions.jsonl`: `0f0cbe0afec4afeb65f164eadc61216e2e6c225fde88bf7ea87d9056617cfcea`
- `submission.zip`: `c58f1bce9334e8af846780ca2ec8a584332d0ab47df1af1b9a96309d612ac7aa`

Expected validation macro-F1: `0.501732141016781` using corrected July data and evaluator.

See `paper/GEMMA31B_FRESH_RECONSTRUCTION_20260805.md` for the method, evidence, limitations, and candidate decision context.
