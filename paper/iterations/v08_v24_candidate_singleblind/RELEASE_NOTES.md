# Improved MuseList candidate: release notes

This prerelease preserves an improved, currently unscored MuseList candidate
for the LM-KBC 2026 shared task.

## Result status

- Validation macro-F1: `0.6915988246789556` on 475 rows.
- Hidden-test score: not yet available.
- Matching Codabench submission: attached to the GitHub prerelease as
  `MuseList_improved_candidate_submission.zip`.
- The published `0.6663` Codabench result belongs only to the scored ancestor
  preserved in release `v1.0.3`; it must not be attributed to this candidate.

## Included in the tagged repository

- final six-page paper and sixteen-page supplement;
- LaTeX sources, bibliography, and ACL style files;
- preserved intermediate paper drafts and page renders;
- a semantic stage manifest with exact validation results and final artifact
  identities;
- an explicit reproduction-readiness statement;
- a marker that keeps the currently submission-ready scored paper unchanged.

## Reproducibility boundary

The final reciprocal-border transformation has been independently rebuilt
byte-for-byte from its frozen parent and archived responses. The complete
ten-stage local lineage is identified and individually archived. This
prerelease does not claim that the public repository already contains one
clean-checkout driver that reissues every model call and rebuilds all ten
added stages. The paper therefore remains a candidate draft until that unified
public package is complete.

## Integrity

The attached submission archive contains 475 predictions in official input
order, passes schema and duplicate-object checks, and has SHA-256
`1af613c7b50a71b8fef76a3d551f4db73e75ee7802c53705a4060876d1d94adf`.
