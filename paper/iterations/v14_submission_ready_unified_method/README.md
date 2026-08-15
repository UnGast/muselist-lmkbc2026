# MuseList final-submission paper with unified-method framing

This directory is an additive paper iteration derived from the preserved
submission-ready paper in `../v13_submission_ready_taller_figure3/`.

It retains the expanded Appendix Figure 3 while presenting MuseList as one
complete architecture rather than a historical checkpoint plus extensions.

Scientific target:

- describe one complete, functionally organized method;
- use cumulative configurations only for explicitly adaptive development
  analysis, with semantic names and no internal version labels;
- report exact validation macro-F1 `0.6915988246789556`;
- report displayed Codabench macro-F1 `0.6700` for final submission `890031`;
- report the downloaded relation-level aggregates for that final submission,
  without using intermediate test submissions as experimental evidence;
- state explicitly that a clean first run may download four pinned Python
  packages before the network-free archived replay begins;
- provide exact archived-response reconstruction of the final artifact and a
  fresh-response audit schedule without overstating hosted determinism.

Current artifacts:

- `submission.pdf`: the single uploadable paper containing the six-page main
  paper, references, and appendix;
- `main.pdf` and `supplement.pdf`: separately compiled components;
- `reproduction_candidate_manifest.json`: semantic stage inventory and exact
  final artifact identities;
- `REPRODUCTION_READINESS.md`: honest release-readiness boundary;
- `../v13_submission_ready_taller_figure3/`: untouched preceding paper.

The clean-checkout driver executes the complete final pipeline from archived
model records and verified deterministic components and reproduces the
submitted prediction file and ZIP byte-for-byte.  A separate manifest
re-executes all 2,917 verification and set-completion calls as a response audit;
it does not assemble fresh responses into a new submission. Hosted outputs may
vary, so exact artifact certification remains tied to archived replay.
