# Muse Glimmer 30B August V5 Reproduction

This is the tracked reproduction bundle for
`lmkbc2026-muse-glimmer30b-august-v5-evidence-unions`.

## Method

The sole neural model is OpenRouter `meta/muse-glimmer-30b`, with
`29,776,626,688` published total parameters. Provider fallback is disabled.

- Stock exchange, borders, and the primary capacity answer use one direct call
  with the first five released-train examples for that relation.
- Area and death city use one direct call with five deterministic
  relevant-diverse released-train examples; the exact target key is excluded.
- Awards use four temperature-zero long-precise frames. Names returned by at
  least two frames are retained. Three additional temperature-0.35 calls
  request recipient-year pairs; pairs without a valid year are discarded, and
  the remaining normalized names are unioned with the four-frame output.
- Capacity receives one additional temperature-zero counter-anchor call that
  sees the primary guess and must independently recall or correct the exact
  capacity. Its numeric-normalized answer is unioned with the primary answer.
- Parsing, normalization, unions, official-order restoration, validation, and
  deterministic ZIP construction are non-neural.

No web search, retrieval, external factual source, extra training, second
model, validation row mask, or test label is used.

## Reconstruction

From `dataset2026/`:

```bash
.venv/bin/python scripts/run_fresh_muse_v5_pipeline.py \
  --split validation \
  --responses-dir reproduction/muse_glimmer30b_august_v5/archived/validation/responses \
  --output-dir runs/rebuild_muse_v5_validation

.venv/bin/python scripts/run_fresh_muse_v5_pipeline.py \
  --split test \
  --responses-dir reproduction/muse_glimmer30b_august_v5/archived/test/responses \
  --output-dir runs/rebuild_muse_v5_test
```

Expected validation macro-F1: `0.6596048340762791`.

| Artifact | SHA-256 |
|---|---|
| Validation predictions | `6ddd6507f8904959d73ce71545a58145eb429aea15e7201705161d92708aeb08` |
| Test predictions | `be74e915567f439b157bc85cdaa5ea1717e5b4844591e114d01099e71d7d5f53` |
| Test submission ZIP | `335bc7f8759629019748380b3372627e3534e8ab0cd332f3d5893f983bd17a00` |

Omit `--responses-dir` for one top-level fresh hosted run. This makes 632
validation calls or 633 test calls. Archived-response reconstruction is
byte-identical; fresh hosted outputs may differ because OpenRouter does not
expose an immutable serving revision or deterministic execution guarantee.
