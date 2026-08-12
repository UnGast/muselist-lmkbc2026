# Muse Glimmer 30B August V8 Reproduction

This is the tracked reproduction bundle for
`lmkbc2026-muse-glimmer30b-august-v8-capacity-self-adjudication`.

V8 preserves v7 except for a train-frozen capacity adjudication. For each
capacity row, it parses the direct value and mines the most frequent, then most
recent, distinct numeric value from the same Muse response's post-question
reasoning. Rows with two candidates receive one additional temperature-zero
call to the same model. The call may select exactly one listed value or abstain;
an exact selection replaces the v7 capacity output and every other result keeps
v7 unchanged.

On released train, this policy raised capacity F1 from `0.2366666667` to
`0.2566666667`. The policy was frozen before validation inference. Its single
complete validation transfer changed 6 rows, raised capacity F1 from
`0.3024054983` to `0.3058419244`, and raised overall macro-F1 from
`0.6645889092` to `0.6652906636`.

The sole neural model remains OpenRouter `meta/muse-glimmer-30b`, with
`29,776,626,688` published total parameters. Provider fallback is disabled.
Candidates come only from the same model's closed-book response. No retrieval,
external facts, second model, validation row mask, or test labels are used.

From `dataset2026/`:

```bash
.venv/bin/python scripts/run_fresh_muse_v8_pipeline.py \
  --split validation \
  --responses-dir reproduction/muse_glimmer30b_august_v8/archived/validation/responses \
  --output-dir runs/rebuild_muse_v8_validation_release

.venv/bin/python scripts/run_fresh_muse_v8_pipeline.py \
  --split test \
  --responses-dir reproduction/muse_glimmer30b_august_v8/archived/test/responses \
  --output-dir runs/rebuild_muse_v8_test_release
```

Omit `--responses-dir` for a fresh hosted run. This makes 852 validation calls
or 850 test calls. Archived reconstruction is byte-identical; fresh hosted
outputs are procedurally reproducible but may differ because OpenRouter does
not expose an immutable serving revision.

| Artifact | SHA-256 |
|---|---|
| Validation predictions | `5b3ea058141ea1ddf5004946385272a942056b464967e882fdd703f3abd725ae` |
| Test predictions | `5670ebb6d1541b7ca10e464c39e6c5bc1ddc2d3d693eebaf623af2c663689daa` |
| Test submission ZIP | `f9da1fc4faf1c136a58c028b3000f74721e5297270802ff49c166dd9da6a264b` |

The private test answers and hidden score are unknown.
