# MuseList final-submission paper with expanded Appendix Figure 3

This directory is an additive paper iteration derived from the preserved
submission-ready scored paper in `../v10_submission_ready_scored/`.

Appendix Figure 3 uses increased vertical stage spacing so its sequential
arrows remain visually distinct at the final page scale.

Scientific target:

- describe the semantic method chain culminating in the unanimous reciprocal
  border verifier;
- report exact validation macro-F1 `0.6915988246789556`;
- report displayed Codabench macro-F1 `0.6700` for final submission `890031`;
- report the downloaded relation-level aggregates for that final submission,
  without using intermediate test submissions as experimental evidence;
- state explicitly that a clean first run may download four pinned Python
  packages before the network-free archived replay begins;
- provide archived-response reconstruction through every added stage and a
  complete fresh-call schedule without overstating hosted determinism.

Current artifacts:

- `submission.pdf`: the single uploadable paper containing the six-page main
  paper, references, and appendix;
- `main.pdf` and `supplement.pdf`: separately compiled components;
- `reproduction_candidate_manifest.json`: semantic stage inventory and exact
  final artifact identities;
- `REPRODUCTION_READINESS.md`: honest release-readiness boundary;
- `../v07_v15_scored_singleblind/`: untouched earlier paper iteration;
- `../v10_submission_ready_scored/`: untouched pre-test-breakdown paper.

The clean-checkout driver rebuilds the scored ancestor, applies all ten added
semantic stages from archived model records and verified deterministic stage
components, and reproduces the improved prediction file and ZIP byte-for-byte.
A separate manifest re-executes all 2,917 improved-stage calls. Hosted outputs
may vary, so the exact historical artifact claim remains tied to the archived
replay.
