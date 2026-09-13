# MuseList — AKBC Shared Task 2026

This repository is the reproducibility package for Adrian Zimmermann's
single-blind system paper, *MuseList: Confidence-Gated Multi-Surface Recall for
Closed-Book Knowledge Base Construction*.

MuseList reaches **0.6915988246789556 development-validation macro-F1** and
**0.6700 hidden-test macro-F1** on final Codabench submission 890031. Earlier
configurations appear only in a semantically named cumulative development
analysis.

## Paper

The [camera-ready paper](paper/iterations/v19_camera_ready_task_citation/camera_ready.pdf)
was submitted to [OpenReview](https://openreview.net/forum?id=4vnaw9MQ5f)
on 13 September 2026. It includes the six-page main paper and the 16-page
double-column appendix. [LaTeX sources](paper/iterations/v19_camera_ready_task_citation/camera_ready_source.zip)
are available alongside the PDF.

The [accepted version](paper/iterations/v14_submission_ready_unified_method/submission.pdf)
is preserved separately.

## Exact final-system replay

Requirements: a POSIX shell and Python 3.12. From the repository root:

```bash
bash reproduce_improved_submission.sh /tmp/muselist-improved-replay
```

The script creates a private pinned replay environment when needed, executes
the complete final pipeline from archived model records and verified
deterministic components, validates official order
and schema, creates the deterministic test ZIP, and fails unless the final
prediction and ZIP match byte for byte.

No network or model call is made during reconstruction after the pinned Python
packages have been installed. The paper supplement contains verbatim prompts,
provider parameters, parser rules, threshold provenance, and worked traces.

## Fresh-response regeneration audit

To audit the recorded prompts with new hosted-model calls, set an OpenAI-compatible
endpoint and credential, then run:

```bash
export LMKBC_API_BASE=https://openrouter.ai/api/v1
export LMKBC_API_KEY=...
python3 dataset2026/reproduction/muse_glimmer30b_improved_candidate/rerun_model_calls.py \
  --output-dir /tmp/muselist-fresh-calls --resume
```

The response-regeneration manifest schedules all 2,917 verification and
set-completion calls, forces Muse Glimmer,
pins the recorded serving route and call parameters, disables fallback, and
records response metadata. Because the hosted endpoint is mutable, fresh calls
provide a procedural stability audit rather than byte-exact replication. The
current driver records fresh responses but does not assemble them into a new
submission. Use `--plan-only` to inspect the full schedule without a network
request.

## Layout

- `paper/iterations/v19_camera_ready_task_citation/`: camera-ready with the
  organizers' requested task citation.
- `paper/iterations/v18_camera_ready_exact_details/`: preserved preceding camera-ready
  PDF, LaTeX sources, and review records.
- `paper/iterations/v14_submission_ready_unified_method/`: preserved accepted
  paper with unified-method framing.
- `paper/iterations/v13_submission_ready_taller_figure3/`: preserved preceding
  submission-ready paper.
- `paper/iterations/v12_submission_ready_final_test_only/`: preserved
  final-test-only paper before the Figure 3 spacing refinement.
- `paper/iterations/v11_submission_ready_test_breakdown/`: preserved preceding
  paper with a broader submission-history discussion.
- `paper/iterations/v10_submission_ready_scored/`: preserved pre-breakdown
  scored paper.
- `paper/iterations/v07_v15_scored_singleblind/`: preserved prior scored paper.
- `dataset2026/reproduction/muse_glimmer30b_improved_candidate/`: improved
  request/response archive, semantic handoffs, checkpoints, and replay drivers.
- `dataset2026/reproduction/`: archived v8 request/response bundle.
- `dataset2026/runs/api_smoke/`: archived v9–v15 response records used by the
  deterministic lineage replay.
- `dataset2026/scripts/`: original parsers, evaluator integration, validators,
  and packaging code.
- `dataset2026/official_release_20260808/`: the post-disambiguation August task
  release used by the scored system.

The hosted endpoint itself was mutable. Therefore identical historical bytes
are guaranteed only by the archived-response contract.

## License and attribution

Reproduction code and paper sources are released under the Apache License 2.0.
Bundled LM-KBC 2026 task files, evaluator code, and prompt templates retain
their upstream attribution in `NOTICE`. Archived hosted-model responses are
included as experiment records required to audit the scored submission.
