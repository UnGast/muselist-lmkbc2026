# Post-Freeze Validation Analysis

This directory contains diagnostic analysis for frozen candidate
`lmkbc2026-gemma31b-robust-v1`. It does not change the candidate, the test
predictions, or the submission ZIP.

From `dataset2026/`, reproduce the report with:

```bash
.venv/bin/python scripts/analyze_final_gemma_ablations.py \
  --output-dir runs/paper_ablation_rebuild
```

The script reassembles 40 variants from the exact archived validation
responses, evaluates them with the official evaluator, compares the matched
one-call definition baseline with the frozen system row by row, and computes a
10,000-sample paired bootstrap interval using seed `20260806`, plus
relation-specific paired intervals using deterministic seeds `20260807` through
`20260812` in sorted relation-ID order.

Tracked artifact hashes:

- `ablation_report.json`: `bb9ed723bd6005bd4897d3799203f3f94a7796488ce70d315a241931bc6ceae4`
- `ablation_summary.tsv`: `160339d85c1c5a49c05871c61bf0ec337c1465431a7e1c19648a4ddb8cce80b5`
- analysis script: `0be553cab30b8bd8dc4a3290e6a1ad2e59fff8d4b3bb0f025b059c58c8ea33ad`

These are post-freeze validation diagnostics. Simpler variants that score
higher in this report must not be substituted into the already frozen test
method after observing validation outcomes.
