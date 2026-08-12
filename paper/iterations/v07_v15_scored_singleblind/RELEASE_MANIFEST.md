# MuseList v15 scored-paper release manifest

This is a new additive paper iteration for
`lmkbc2026-muse-glimmer30b-v15-award-substantial-list`. It follows
`CANDIDATE_TO_PAPER_WORKFLOW.md` and `paper/PAPER_AND_SUPPLEMENT_SPEC.md` and
does not replace any earlier paper or experiment record.

## Frozen scored artifact

- Official Codabench hidden-test macro-F1: `0.6663`
- Submitted ZIP:
  `dataset2026/runs/candidate_muse_v15_award_substantial_list_test/submission.zip`
- ZIP SHA-256:
  `ce1364c80aaa53ca8523edf588a4f3fc39b15743348af86692d2a7675f291c61`
- Contained test predictions SHA-256:
  `c03c2fb6063471174e43e378f8b6ea58b66ff9d2b799313977589718749c6182`
- Validation macro-F1: `0.6675598617305407`
- Validation predictions SHA-256:
  `24154b08a29a93c9e2a25fcffa67f52b73878d59bff2963a64e6bd5a1141eff5`

The Codabench submission ID, timestamp, and leaderboard rank are not available
in the local record and are intentionally not inferred.

## Final documents

- `muselist_v15_lmkbc2026_paper.pdf` — 6 A4 pages, ACL single-blind layout,
  SHA-256 `fb9b2b23f20f934e158de214f122e0f4c2fc9ff3746709ccd54a4a295731ea68`
- `muselist_v15_lmkbc2026_supplement.pdf` — 11 A4 pages,
  SHA-256 `4c36d56bf951dbbf07f13e4203e68cd983b842c4edec7bcb6dd79bd2986e91ae`
- `main.tex` — SHA-256
  `21a49a1dfe39b29b704b709af1c695ebb7fa53a12c5e3705d6eb0cb2d601b1c0`
- `supplement.tex` — SHA-256
  `f2b3446cfe65652a17ec72c7c77aba7acb20aee2e83472e02a2d36bdfc8f2a0b`

Adrian Zimmermann is the confirmed author and is listed as an independent
researcher. Simon Razniewski remains a prospective co-author and is not listed
without explicit authorship and affiliation confirmation.

## Exact archived-response reconstruction

Run from the repository root:

```bash
bash paper/iterations/v07_v15_scored_singleblind/reproduce_full_v15.sh
```

The command creates a private Python 3.12 environment from the fully pinned
`requirements-replay.txt` file if needed, reconstructs v8 from archived raw
model responses, replays every v9/v11/v12/v13/v15 parser and deterministic
transform, evaluates validation, creates the deterministic test ZIP, and fails
unless all checkpoint and final hashes match. The replay was run successfully
after the portability changes and again from the sanitized release tree.

Replay-control identities:

- `requirements-replay.txt`: `5e8078856f1177aec709fd539801ab2146da4547b8adb49c08d2853c8a69c7bf`
- `prepare_replay_env.sh`: `f53be666f1c7a124e7fdcdfa948fe3be96d4083bed3f30eb7cc212e89449b98c`
- `reproduce_full_v15.sh`: `577cd0829076154137322514bb6370f0c2e78cca694246af3f04c9fa7528fb7a`
- `execution_accounting.json`: `0e4d57d26cdfd9e21f2c45575291c1237666bb74d9c7414bf7ba7367150abcf2`

The exact-reproduction contract begins from archived model responses. A fresh
call to the mutable hosted endpoint is documented procedurally but is not
claimed to reproduce identical bytes.

## QA and review record

- Compiled with Tectonic and the vendored ACL single-blind style.
- All 6 paper and 11 supplement pages were rendered at 144 dpi under
  `render/final/` and inspected individually after the substantive revisions.
- No overfull horizontal content, unresolved references, unresolved citations,
  clipping, overlap, or missing glyphs remain. The main-paper build retains a
  harmless 0.642-point bibliography-column vertical-balance warning.
- Independent subagent review covered layout, visual hierarchy, scientific
  content, challenge compliance, and reproducibility. Its blocking and
  important local findings were addressed before the final render.
- Intermediate snapshots are preserved under `versions/v00_from_v06/`,
  `versions/v01_scored_content/`, and `versions/v02_critic_revised/`.

## Public release

The sanitized release tree is `release/muselist-lmkbc2026/` and the immutable
public release is
<https://github.com/UnGast/muselist-lmkbc2026/tree/v1.0.0>.
