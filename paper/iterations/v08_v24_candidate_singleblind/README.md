# Improved MuseList candidate paper

This directory is an additive paper iteration derived from the preserved
single-blind scored paper in `../v07_v15_scored_singleblind/`.

Scientific target:

- describe the semantic method chain culminating in the unanimous reciprocal
  border verifier;
- report exact validation macro-F1 `0.6915988246789556`;
- identify the matching unscored test ZIP without attributing the older
  `0.6663` hidden-test score to it;
- extend archived-response and fresh-call reconstruction through every added
  stage before claiming full end-to-end reproducibility.

Current artifacts:

- `main.pdf` and `supplement.pdf`: current reviewed candidate draft;
- `main_draft1.*`, `main_draft2.*`, and `supplement_draft1.*`: preserved
  intermediate versions;
- `reproduction_candidate_manifest.json`: semantic stage inventory and exact
  final artifact identities;
- `REPRODUCTION_READINESS.md`: honest release-readiness boundary;
- `../v07_v15_scored_singleblind/`: untouched submission-ready paper for the
  scored `0.6663` system.

The final reciprocal-border transformation has been independently reproduced
byte-for-byte from its frozen input. The complete ten-stage local lineage is
understood and individually archived, but a unified clean-checkout archived
replay and fresh-call driver for the improved chain still need to be packaged
under a new immutable public tag before the paper can claim end-to-end public
reproduction.
