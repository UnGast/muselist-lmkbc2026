# Muse Glimmer 30B August V4 Reproduction

This directory is the tracked reproduction bundle for
`lmkbc2026-muse-glimmer30b-august-v4-award-multiframe`.

## Exact method

- One neural model: OpenRouter `meta/muse-glimmer-30b`, published total
  parameter count `29,776,626,688`.
- Temperature `0`, top-p `1`, reasoning effort `low`, provider fallbacks off.
- Five released-train demonstrations per call. Stock, borders, and capacity use
  the first five relation rows. Area and death city use five deterministic
  relevant-diverse demonstrations, excluding the exact target key.
- Awards use four fixed `award_long_precise` frames and retain normalized names
  appearing in at least two calls.
- Every other relation uses one direct call and no factual postprocessing beyond
  final-JSON parsing, normalization, and deduplication.
- Failed or blank calls are retried at an 8192-token budget. A terminal failure
  becomes an explicitly recorded empty prediction.

## Byte-identical reconstruction

From `dataset2026/`:

```bash
.venv/bin/python scripts/run_fresh_muse_pipeline.py \
  --split validation \
  --responses-dir reproduction/muse_glimmer30b_august_v4/archived/validation/responses \
  --output-dir runs/rebuild_muse_validation

.venv/bin/python scripts/run_fresh_muse_pipeline.py \
  --split test \
  --responses-dir reproduction/muse_glimmer30b_august_v4/archived/test/responses \
  --output-dir runs/rebuild_muse_test
```

Expected validation macro-F1: `0.6586708580044631`.

Expected test artifacts:

| Artifact | SHA-256 |
|---|---|
| `predictions.jsonl` | `c85c3d9c2516cf27a96a2ebe470aa28e10c62174210977f97bd3a3e013e8eec2` |
| `submission.zip` | `889bbaca1a0b7db61b7bcf90c5b82cc5c7194cf9e09c0b9f5f4714c0e2659fbc` |

## Fresh inference

Export `LMKBC_API_BASE=https://openrouter.ai/api/v1` and a valid
`LMKBC_API_KEY`, then omit `--responses-dir`:

```bash
.venv/bin/python scripts/run_fresh_muse_pipeline.py \
  --split test \
  --output-dir runs/fresh_muse_test
```

Fresh hosted inference is procedurally reproducible but may not be byte-identical
because the provider does not expose an immutable serving revision or deterministic
seed guarantee. Archived-response reconstruction is byte-identical.

## Legality boundary

The pipeline uses released train labels only as in-context examples. It performs
no web access, retrieval, knowledge-base lookup, extra training, or second-model
verification. Repeated calls use the same 29.8B model, so the summed inference-time
neural parameter count remains below the challenge's 32B limit.
