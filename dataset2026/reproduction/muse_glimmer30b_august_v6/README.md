# Muse Glimmer 30B August V6 Reproduction

This is the tracked reproduction bundle for
lmkbc2026-muse-glimmer30b-august-v6-award-era-union.

## Change From V5

V6 preserves every v5 prediction and adds one train-gated award component.
Five same-model calls partition recipient recall into disjoint time ranges:
before 1950, 1950-1979, 1980-1999, 2000-2009, and 2010-present. Each output
must contain recipient-year pairs. Invalid pairs are discarded, years are
removed, and the normalized names are unioned with the complete v5 award set.

The fixed union raises train award F1 from 0.4950621865 to 0.5252248973.
After the method was frozen, its one complete validation transfer raised award
F1 from 0.1685312059 to 0.2052747734 and overall macro-F1 from
0.6596048341 to 0.6603783829.

The sole neural model remains OpenRouter meta/muse-glimmer-30b, with
29,776,626,688 published total parameters. Provider fallback is disabled.
No retrieval, external facts, second model, validation row masks, or test labels
are used.

## Reconstruction

From dataset2026:

    .venv/bin/python scripts/run_fresh_muse_v6_pipeline.py \
      --split validation \
      --responses-dir reproduction/muse_glimmer30b_august_v6/archived/validation/responses \
      --output-dir runs/rebuild_muse_v6_validation

    .venv/bin/python scripts/run_fresh_muse_v6_pipeline.py \
      --split test \
      --responses-dir reproduction/muse_glimmer30b_august_v6/archived/test/responses \
      --output-dir runs/rebuild_muse_v6_test

Omit --responses-dir for one fresh hosted run. This makes 682 validation
calls or 683 test calls. Archived reconstruction is byte-identical; fresh
hosted outputs may differ because OpenRouter does not expose an immutable
serving revision.

| Artifact | SHA-256 |
|---|---|
| Validation predictions | 6808c7630c599cf12887c2f2c6e743a1d42a7ed13658133dab91a596702cc6a9 |
| Test predictions | 1dc757acc486257c0fef45d6349b2a910da5e27bdfab59880600db56d29ebbf8 |
| Test submission ZIP | 741cffd68ea18504527644e7713a1f33101eb7b276068388fa49e1b0554a109d |
