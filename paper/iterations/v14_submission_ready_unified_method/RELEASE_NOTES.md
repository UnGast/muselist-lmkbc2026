# Unified-method MuseList paper: release notes

This release presents the scored MuseList system for the LM-KBC 2026 shared
task as one complete method.

## Result status

- Validation macro-F1: `0.6915988246789556` on 475 rows.
- Hidden-test macro-F1: displayed `0.6700` for Codabench submission `890031`
  (`submission_o5.zip`, completed 2026-08-15 14:20).
- Exact hidden-test macro-F1: `0.6699533713255102`; the release records the
  downloaded precision, recall, and F1 aggregates for all six relations.
- Matching Codabench submission: attached to the GitHub release as
  `MuseList_improved_candidate_submission.zip`.
- Cumulative configurations are analyzed only through development validation,
  with semantic component names and explicit non-causal qualification; no other
  test score is reported in the paper.

## Included in the tagged repository

- one uploadable PDF with a six-page main paper, references, and appendix;
- LaTeX sources, bibliography, and ACL style files;
- final page renders, with earlier paper iterations preserved separately;
- a semantic stage manifest with exact validation results and final artifact
  identities;
- an explicit reproduction-readiness statement;
- a marker that keeps the currently submission-ready scored paper unchanged.

## Reproducibility boundary

`bash reproduce_improved_submission.sh OUTPUT` executes the complete final pipeline
from archived model records and verified deterministic components, validates
475 rows, and reproduces the submitted prediction
and ZIP byte-for-byte. A separate public manifest can re-execute all 2,917
verification and set-completion calls as a fresh-response audit. It does not
assemble fresh responses into a new submission. Hosted inference is not
expected to reproduce historical bytes, so exact certification remains based
on archived replay. A clean first run may download four pinned Python packages;
after that bootstrap, replay makes no network or model calls.

## Integrity

The attached submission archive contains 475 predictions in official input
order, passes schema and duplicate-object checks, and has SHA-256
`1af613c7b50a71b8fef76a3d551f4db73e75ee7802c53705a4060876d1d94adf`.
