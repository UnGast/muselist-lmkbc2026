# Gemma 31B Supported Alternative

This directory defines the non-active alternative candidate
`lmkbc2026-gemma31b-supported-v1`. It does not replace the frozen candidate in
`reproduction/final_candidate/active_candidate.json`.

The system uses only `google/gemma-4-31B-it` (31B parameters) and deterministic
postprocessing. It does not use the historical Qwen-plus-Gemma root behind the
validation-only `0.6231367958` artifact.

## Rebuild from archived responses

From `dataset2026/`:

```bash
.venv/bin/python scripts/run_alternative_gemma_pipeline.py \
  --split validation \
  --responses-dir reproduction/gemma31b_robust_v1/archived/validation/packs \
  --output-dir runs/rebuild_supported_validation

.venv/bin/python scripts/run_alternative_gemma_pipeline.py \
  --split test \
  --responses-dir reproduction/gemma31b_robust_v1/archived/test/packs \
  --output-dir runs/rebuild_supported_test
```

## Fresh inference

Load the SCADS credentials into `LMKBC_API_BASE` and `LMKBC_API_KEY`, then run:

```bash
.venv/bin/python scripts/run_alternative_gemma_pipeline.py \
  --split test \
  --output-dir runs/fresh_supported_test
```

The command exports 974 requests, runs inference with provider fallback
disabled, rejects incomplete response sets, assembles predictions, validates
the official row order and schema, and writes a deterministic one-file ZIP.

## Current evidence

- Fresh-response validation macro-F1: `0.5135797075`.
- Frozen submitted system on the same responses: `0.5017321410`.
- Paired bootstrap (200 resamples): mean delta `+0.0117849628`, positive rate
  `0.940`, p05 `-0.0006754520`.
- Hidden-test score: unknown until the alternative ZIP is submitted.

The small negative bootstrap tail and lower fold minimum mean this remains an
experimental alternative, not the active paper candidate.
