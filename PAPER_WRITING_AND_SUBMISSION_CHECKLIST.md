# Paper-writing and submission checklist

This is the handoff file for revising or independently auditing the MuseList
paper. Preserve every released paper iteration; create a new directory instead
of overwriting an old one.

## Scientific writing rules

- Write for an external reader. Use semantic method names, not experiment
  numbers or internal debug labels.
- Present MuseList as one complete method organized by function: relation-wise
  generation, parsing, verification/gating, and final assembly. Do not frame
  the paper as an old checkpoint plus patches. If a cumulative development
  table is useful, name configurations semantically, place the initial
  configuration only in that table, and state that adjacent differences are
  descriptive rather than isolated causal effects.
- State that the validation result is adaptive development evidence.
  The frozen final artifact received displayed Codabench macro-F1 0.6700
  as final submission 890031. Do not report test scores for intermediate
  systems; analyze cumulative configurations through development validation. Use the
  downloaded Codabench relation metrics recorded in
  `codabench_result.json`; do not infer private row-level labels.
- Distinguish one model from multiple serving routes: DeepInfra, Together, and
  Fireworks served Muse Glimmer and do not add neural parameters.
- Explain why Muse was selected: open weights, Apache-2.0 model card, 29.8B
  parameters under the 32B ceiling, long structured outputs, and provider
  pinning. Do not claim a controlled best-model comparison.
- Keep file digests in machine-readable manifests. Do not fill the paper with
  SHA strings.
- Use one uninterrupted trace per relation: official row, prompts/candidates,
  parsed evidence, deterministic gate, and final row.
- Expand the high-level architecture in the appendix through every executable
  branch and every added method, with legible arrows and labels.
- Describe exact archived artifact replay separately from fresh hosted
  response regeneration. Do not claim that fresh calls are byte-deterministic
  or that the current fresh driver assembles a new submission unless it does.
- Report rejected experiments only when they teach a general lesson; keep
  experiment-log detail in the repository.
- Keep release engineering, immutable-tag history, superseded-paper status,
  and internal checkpoint reconstruction out of the scientific narrative.

## Reproduction checks

1. From a clean checkout, run `bash reproduce_improved_submission.sh OUTPUT`.
2. Require the final PASS assertion, 475 rows, exact official key order, no
   schema errors, no duplicate object strings, and a valid one-member ZIP.
3. Run `python3 .../rerun_model_calls.py --output-dir /tmp/muselist-plan
   --plan-only` and require exactly 2,917 improved-stage requests with every
   pack present.
4. Confirm every archived response reports Muse Glimmer; a stale pack label
   must be overridden by the fresh-call manifest.
5. Scan the full commit and release assets for credentials and private keys.
6. Render every page after substantial edits. Inspect diagrams at full size,
   not only as contact sheets. Obtain an independent layout/content critique.
7. Check that all fonts are embedded, the main paper is at most six pages, and
   no internal version tokens or 64-character digests appear in the PDF.

## Official submission facts checked 2026-08-15

- The dedicated shared-task page says single-blind, ACL style, double column,
  maximum six pages of main content, public GitHub code, and an August 15
  deadline for test output, code, and system paper.
- The general AKBC workshop page conflicts: it says double-blind and four
  pages plus references for shared-task papers. The dedicated task page is the
  more specific instruction, but this conflict should be confirmed with the
  organizers if time permits.
- OpenReview has one PDF upload field. Upload the combined `submission.pdf`,
  not a separate appendix PDF.
- Use Adrian Zimmermann as the sole author unless another person explicitly
  agrees to coauthorship. Affiliation: Technische Universitaet Dresden and
  ScaDS.AI Dresden/Leipzig. Email:
  `adrian.zimmermann@mailbox.tu-dresden.de`.
- Submit early enough to resolve profile or PDF-validation issues. The public
  repository and release tag must exist before the paper claims they do.
