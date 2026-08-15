# Active-Candidate Pointer

`active_candidate.json` identifies the current paper and unscored submission
candidate: `lmkbc2026-muse-glimmer30b-confidence-gated-multisurface`.

The tracked reproduction bundle is
`../muse_glimmer30b_improved_candidate/`. From the repository root,
reconstruct and verify the frozen test artifact with:

```bash
bash reproduce_improved_submission.sh /tmp/muselist-improved-replay
```

The previous scored system and former Gemma/Qwen bundles remain historical.
The improved driver reconstructs the scored Muse ancestor, then applies only
the ten accepted semantic extensions documented in the bundle.
