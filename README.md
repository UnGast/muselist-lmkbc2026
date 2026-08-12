# MuseList — AKBC Shared Task 2026

This repository is the reproducibility package for Adrian Zimmermann's
single-blind system paper, *MuseList: Source-Surface Continuation for
Closed-Book Knowledge Base Construction at the AKBC Shared Task 2026*.

Latest scored-paper release: `v1.0.2` (earlier tags remain immutable).

The exact submitted ZIP scored **0.6663 macro-F1** on Codabench. Its SHA-256
is `ce1364c80aaa53ca8523edf588a4f3fc39b15743348af86692d2a7675f291c61`.

## Exact offline replay

Requirements: a POSIX shell and Python 3.12. From the repository root:

```bash
bash paper/iterations/v07_v15_scored_singleblind/reproduce_full_v15.sh
```

The script creates a private pinned replay environment when needed, rebuilds
the complete v8→v15 lineage from archived model responses, evaluates the
released validation split with the official evaluator, creates the deterministic
test ZIP, and fails unless all checkpoint and final hashes match.

Expected final identities:

- validation macro-F1: `0.6675598617305407`
- validation predictions: `24154b08a29a93c9e2a25fcffa67f52b73878d59bff2963a64e6bd5a1141eff5`
- test predictions: `c03c2fb6063471174e43e378f8b6ea58b66ff9d2b799313977589718749c6182`
- test ZIP: `ce1364c80aaa53ca8523edf588a4f3fc39b15743348af86692d2a7675f291c61`

No network or model call is made during reconstruction after the pinned Python
packages have been installed. The paper supplement contains verbatim prompts,
provider parameters, parser rules, threshold provenance, and worked traces.

## Fresh-call procedural replication

To rebuild the complete procedure with new hosted-model calls, set an
OpenAI-compatible endpoint and credential, then run:

```bash
export LMKBC_API_BASE=https://openrouter.ai/api/v1
export LMKBC_API_KEY=...
bash paper/iterations/v07_v15_scored_singleblind/run_fresh_v15.sh
```

The driver requires explicit confirmation, freezes one configuration before
validation and test, supplies inference only subject/relation projections,
regenerates dependent prompts from same-run parents, and records per-stage
hashes, provider metadata, usage, and cost when returned. Because the hosted
endpoint is mutable, fresh calls provide procedural—not byte-exact—replication.
The companion `test_fresh_v15.sh` suite makes no external calls and reproduces
the historical prediction and ZIP hashes through the dynamic driver.

## Layout

- `paper/iterations/v07_v15_scored_singleblind/`: paper, supplement, replay
  entry point, environment lock, and release records.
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
