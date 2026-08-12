# MuseList v15 scored single-blind paper iteration

This directory is an additive, immutable paper iteration for
`lmkbc2026-muse-glimmer30b-v15-award-substantial-list`. It replaces neither
the historical v00-v05 paper iterations nor the earlier ReportLab draft under
`paper/v15_award_list/`.

The authoritative build outputs are compiled from LaTeX with Tectonic and the
vendored ACL single-blind style. Every substantial revision is snapshotted under
`versions/`; every compiled page is rendered under `render/` for visual QA.

The paper reports the official Codabench test macro-F1 of `0.6663` for the
byte-identified submission. Adrian Zimmermann is the confirmed author. Simon
Razniewski is not listed unless authorship and affiliation are explicitly
confirmed before release.

Build from this directory:

```bash
tectonic -X compile --keep-logs --keep-intermediates main.tex
tectonic -X compile --keep-logs --keep-intermediates supplement.tex
```

The system artifacts are reconstructed and scored with:

```bash
bash reproduce_full_v15.sh
```

This rebuilds v8 directly from archived model responses, replays every
v9/v11/v12/v13/v15 deterministic transform, checks every complete-system
checkpoint hash, evaluates validation, and reproduces the final test ZIP.
The pinned replay environment is created automatically with Python 3.12 when
needed. Exact reproducibility begins from the archived raw model responses;
the supplement separately documents all original model-call payloads and
provider settings.

The exact submitted ZIP is:

`dataset2026/runs/candidate_muse_v15_award_substantial_list_test/submission.zip`

with SHA-256
`ce1364c80aaa53ca8523edf588a4f3fc39b15743348af86692d2a7675f291c61`.

The sanitized public-release tree is staged at
`release/muselist-lmkbc2026/` and published at
<https://github.com/UnGast/muselist-lmkbc2026/tree/v1.0.1>.
