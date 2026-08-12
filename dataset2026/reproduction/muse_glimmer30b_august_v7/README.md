# Muse Glimmer 30B August V7 Reproduction

This is the tracked reproduction bundle for
`lmkbc2026-muse-glimmer30b-august-v7-stock-rdf-fallback`.

V7 preserves every v6 prediction, makes one additional closed-book RDF/P414
source-completion call per stock row, and uses its result only when the v6 stock
answer is empty. This policy was frozen after full released-train evaluation:
stock F1 rose from `0.7366666667` to `0.7446666667`. Its single full validation
transfer changed eight rows, raised stock F1 from `0.7769047619` to
`0.7969047619`, and raised overall macro-F1 from `0.6603783829` to
`0.6645889092`.

The sole neural model remains OpenRouter `meta/muse-glimmer-30b`, with
`29,776,626,688` published total parameters. Provider fallback is disabled.
No retrieval, external facts, second model, validation row mask, or test labels
are used.

From `dataset2026/`:

```bash
.venv/bin/python scripts/run_fresh_muse_v7_pipeline.py \
  --split validation \
  --responses-dir reproduction/muse_glimmer30b_august_v7/archived/validation/responses \
  --output-dir runs/rebuild_muse_v7_validation

.venv/bin/python scripts/run_fresh_muse_v7_pipeline.py \
  --split test \
  --responses-dir reproduction/muse_glimmer30b_august_v7/archived/test/responses \
  --output-dir runs/rebuild_muse_v7_test
```

Omit `--responses-dir` for one fresh hosted run. This makes 782 validation
calls or 783 test calls. Archived reconstruction is byte-identical; fresh
hosted outputs may differ because OpenRouter does not expose an immutable
serving revision.

| Artifact | SHA-256 |
|---|---|
| Validation predictions | `ee4c2b72d526ed68a946f12524600a955912df38b83269cf722c96df480068bb` |
| Test predictions | `1dc32c833c7fc5a3bb3c4b5e5aaaaa9e3bdda0e8bfa9ca7f4ab836845ff8f3b8` |
| Test submission ZIP | `de8346e93a53d995c3de84daf17c0db435bb899e9377bf9cedd4e61075f7cadb` |
