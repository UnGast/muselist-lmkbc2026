# Improved MuseList candidate: release notes

This release preserves the scored improved MuseList candidate
for the LM-KBC 2026 shared task.

## Result status

- Validation macro-F1: `0.6915988246789556` on 475 rows.
- Hidden-test macro-F1: displayed `0.6700` for Codabench submission `890031`
  (`submission_o5.zip`, completed 2026-08-15 14:20).
- Exact hidden-test macro-F1: `0.6699533713255102`; the release records the
  downloaded precision, recall, and F1 aggregates for all six relations.
- The immediate submitted parent (`888173`) scores `0.6710752903421661`.
  Its only displayed relation-level difference is land-border F1 (`0.9731`
  versus `0.9652`), documenting negative transfer of the final border stage.
- Matching Codabench submission: attached to the GitHub release as
  `MuseList_improved_candidate_submission.zip`.
- The earlier `0.6663` Codabench result belongs only to the scored ancestor
  preserved in release `v1.0.3`.

## Included in the tagged repository

- one uploadable PDF with a six-page main paper, references, and appendix;
- LaTeX sources, bibliography, and ACL style files;
- preserved intermediate paper drafts and page renders;
- a semantic stage manifest with exact validation results and final artifact
  identities;
- an explicit reproduction-readiness statement;
- a marker that keeps the currently submission-ready scored paper unchanged.

## Reproducibility boundary

`bash reproduce_improved_submission.sh OUTPUT` rebuilds the scored ancestor and
all ten improved stages from archived model records and verified deterministic
stage components, validates 475 rows, and reproduces the candidate prediction
and ZIP byte-for-byte. A separate public manifest can re-execute all 2,917
improved-stage calls. Hosted inference is not expected to reproduce historical
bytes, so exact certification remains based on archived replay. A clean first
run may download four pinned Python packages; after that bootstrap, replay
makes no network or model calls.

## Integrity

The attached submission archive contains 475 predictions in official input
order, passes schema and duplicate-object checks, and has SHA-256
`1af613c7b50a71b8fef76a3d551f4db73e75ee7802c53705a4060876d1d94adf`.
