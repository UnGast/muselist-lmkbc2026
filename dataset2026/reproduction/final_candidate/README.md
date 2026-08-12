# Active-Candidate Pointer

`active_candidate.json` identifies the current paper and submission system:
`lmkbc2026-muse-glimmer30b-august-v8-capacity-self-adjudication`.

The tracked reproduction bundle is `../muse_glimmer30b_august_v8/`. From the
`dataset2026` root, reconstruct and verify the frozen test artifact with:

```bash
.venv/bin/python scripts/run_fresh_muse_v8_pipeline.py \
  --split test \
  --responses-dir reproduction/muse_glimmer30b_august_v8/archived/test/responses \
  --output-dir runs/rebuild_muse_v8_test
```

The former Gemma and Qwen bundles remain historical and are not inputs to this
candidate.
